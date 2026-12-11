"""Desktop interface with an interactive OpenStreetMap view."""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from datetime import date, timedelta
from typing import Any

import numpy as np
import tkinter as tk
from PIL import Image, ImageDraw, ImageTk
from tkinter import messagebox, ttk
from tkintermapview import TkinterMapView
from tkintermapview.utility_functions import decimal_to_osm

from src.config import RISK_COLORS, RISK_LABELS, TARGET_PROVINCE
from src.georef_client import get_province_geometry
from src.predict import _risk_surface, predict_future_risk, predict_risk

logger = logging.getLogger(__name__)

_FORECAST_CACHE_TTL_SECONDS = 600


def _fit_zoom(
    bounds: list[list[float]],
    width: int,
    height: int,
    tile_size: int = 256,
    min_zoom: int = 0,
    max_zoom: int = 19,
) -> int:
    """Return an integer zoom that fits geographic bounds with a small margin."""
    if width <= 0 or height <= 0 or tile_size <= 0:
        raise ValueError("El tamaño del mapa y de las teselas debe ser positivo.")

    min_lat, min_lon = bounds[0]
    max_lat, max_lon = bounds[1]
    upper_left = decimal_to_osm(max_lat, min_lon, 0)
    lower_right = decimal_to_osm(min_lat, max_lon, 0)
    tile_width = lower_right[0] - upper_left[0]
    tile_height = lower_right[1] - upper_left[1]
    if tile_width <= 0 or tile_height <= 0:
        raise ValueError("Los límites geográficos del mapa no son válidos.")

    available_width = width * 0.9
    available_height = height * 0.9
    zoom_for_width = math.log2(available_width / (tile_size * tile_width))
    zoom_for_height = math.log2(available_height / (tile_size * tile_height))
    return max(min_zoom, min(max_zoom, math.floor(min(zoom_for_width, zoom_for_height))))


class SurfaceMapView(TkinterMapView):
    """Map view that renders the risk surface as one movable canvas image."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._surface_image: Image.Image | None = None
        self._surface_photo: ImageTk.PhotoImage | None = None
        self._surface_canvas_id: int | None = None
        self._surface_bounds: tuple[float, float, float, float] | None = None
        self._surface_render_key: tuple[int, int, int] | None = None
        super().__init__(*args, **kwargs)

    def set_surface_overlay(self, surface: np.ndarray, bounds: list[list[float]]) -> None:
        """Install a transparent RGBA surface without creating hundreds of polygons."""
        self.clear_surface_overlay()
        self._surface_image = Image.fromarray(surface, mode="RGBA")
        self._surface_bounds = (
            float(bounds[0][0]),
            float(bounds[0][1]),
            float(bounds[1][0]),
            float(bounds[1][1]),
        )
        self._update_surface_overlay()

    def clear_surface_overlay(self) -> None:
        if self._surface_canvas_id is not None:
            self.canvas.delete(self._surface_canvas_id)
        self._surface_canvas_id = None
        self._surface_photo = None
        self._surface_image = None
        self._surface_bounds = None
        self._surface_render_key = None

    def _update_surface_overlay(self) -> None:
        if self._surface_image is None or self._surface_bounds is None:
            return
        min_lat, min_lon, max_lat, max_lon = self._surface_bounds
        zoom = round(self.zoom)
        upper_left = decimal_to_osm(max_lat, min_lon, zoom)
        lower_right = decimal_to_osm(min_lat, max_lon, zoom)
        tile_width = self.lower_right_tile_pos[0] - self.upper_left_tile_pos[0]
        tile_height = self.lower_right_tile_pos[1] - self.upper_left_tile_pos[1]
        if tile_width <= 0 or tile_height <= 0 or self.width <= 0 or self.height <= 0:
            return

        image_width = max(1, round((lower_right[0] - upper_left[0]) / tile_width * self.width))
        image_height = max(1, round((lower_right[1] - upper_left[1]) / tile_height * self.height))
        render_key = (zoom, image_width, image_height)
        if render_key != self._surface_render_key:
            resampling = getattr(Image, "Resampling", Image).LANCZOS
            resized = self._surface_image.resize((image_width, image_height), resampling)
            self._surface_photo = ImageTk.PhotoImage(resized)
            self._surface_render_key = render_key

        canvas_x = (upper_left[0] - self.upper_left_tile_pos[0]) / tile_width * self.width
        canvas_y = (upper_left[1] - self.upper_left_tile_pos[1]) / tile_height * self.height
        if self._surface_canvas_id is None:
            self._surface_canvas_id = self.canvas.create_image(
                canvas_x,
                canvas_y,
                anchor=tk.NW,
                image=self._surface_photo,
                tags="surface",
            )
        else:
            self.canvas.coords(self._surface_canvas_id, canvas_x, canvas_y)
            self.canvas.itemconfigure(self._surface_canvas_id, image=self._surface_photo)
        try:
            self.canvas.tag_lower(self._surface_canvas_id, "marker")
        except tk.TclError:
            pass

    def draw_move(self, called_after_zoom: bool = False) -> None:
        super().draw_move(called_after_zoom=called_after_zoom)
        self._update_surface_overlay()

    def draw_zoom(self) -> None:
        super().draw_zoom()
        self._update_surface_overlay()

    def fading_move(self) -> None:
        self.fading_possible = False


class FireRiskDesktopApp:
    """Tkinter application with OSM tiles, pan/zoom and selectable markers."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(f"Fire Risk Predictor - {TARGET_PROVINCE}")
        self.root.geometry("1250x820")
        self.days_ahead = tk.IntVar(value=0)
        self.status = tk.StringVar(value="Seleccioná un día y presioná Renderizar mapa.")
        self.info = tk.StringVar(value="Seleccioná un centroide para ver sus datos.")
        self._marker_icons: dict[str, ImageTk.PhotoImage] = {}
        self._map_bounds: list[list[float]] | None = None
        self._map_view_initialized = False
        self._forecast_cache: dict[
            str, tuple[float, list[dict[str, Any]], np.ndarray, list[list[float]]]
        ] = {}
        self._build_widgets()

    def _build_widgets(self) -> None:
        controls = ttk.Frame(self.root, padding=18, width=285)
        controls.pack(side="left", fill="y")
        controls.pack_propagate(False)
        ttk.Label(controls, text="Fire Risk Predictor", font=("TkDefaultFont", 14, "bold")).pack(anchor="w")
        ttk.Label(controls, text=f"Provincia fija: {TARGET_PROVINCE}").pack(anchor="w", pady=(18, 8))
        ttk.Label(controls, text="Horizonte de pronóstico").pack(anchor="w")
        slider = tk.Scale(controls, from_=0, to=15, orient="horizontal", variable=self.days_ahead, resolution=1, showvalue=True, command=self._update_date_label)
        slider.pack(fill="x")
        self.date_label = ttk.Label(controls, text=self._date_text())
        self.date_label.pack(anchor="w", pady=(0, 18))
        self.render_button = ttk.Button(controls, text="Renderizar mapa", command=self.render_map)
        self.render_button.pack(fill="x")
        self.center_button = ttk.Button(
            controls, text="Enfocar Misiones", command=self._center_map, state="disabled"
        )
        self.center_button.pack(fill="x", pady=(6, 0))
        ttk.Separator(controls).pack(fill="x", pady=18)
        ttk.Label(controls, text="Municipio seleccionado", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        ttk.Label(controls, textvariable=self.info, wraplength=245, justify="left").pack(anchor="w", pady=(6, 0))
        ttk.Label(controls, textvariable=self.status, wraplength=245).pack(anchor="w", pady=(18, 0))
        ttk.Label(controls, text="© OpenStreetMap contributors", wraplength=245).pack(anchor="w", pady=(18, 0))

        self.map_widget = SurfaceMapView(self.root, corner_radius=0)
        self.map_widget.pack(side="right", fill="both", expand=True)
        self.map_widget.set_tile_server("https://tile.openstreetmap.org/{z}/{x}/{y}.png", max_zoom=19)
        self._build_legend()

    def _build_legend(self) -> None:
        legend = tk.Frame(self.map_widget, bg="white", bd=1, relief="solid")
        legend.place(relx=0.985, rely=0.985, anchor="se")
        for risk_id, label in RISK_LABELS.items():
            row = tk.Frame(legend, bg="white")
            row.pack(anchor="w", padx=7, pady=2)
            tk.Label(row, bg=RISK_COLORS[risk_id], width=2, height=1, relief="solid", bd=1).pack(side="left")
            tk.Label(row, text=label, bg="white", fg="#263238", padx=5).pack(side="left")

    def _date_text(self) -> str:
        target = date.today() + timedelta(days=self.days_ahead.get())
        return f"Fecha: {target.isoformat()}"

    def _update_date_label(self, _: str) -> None:
        self.date_label.configure(text=self._date_text())

    def render_map(self) -> None:
        days_ahead = self.days_ahead.get()
        self.render_button.configure(state="disabled")
        self.status.set("Consultando pronóstico y preparando mapa...")
        threading.Thread(target=self._render_worker, args=(days_ahead,), daemon=True).start()

    def _render_worker(self, days_ahead: int) -> None:
        try:
            target_date = date.today() + timedelta(days=days_ahead)
            cache_key = target_date.isoformat()
            cached = self._forecast_cache.get(cache_key)
            if cached and time.monotonic() - cached[0] < _FORECAST_CACHE_TTL_SECONDS:
                _, results, surface, bounds = cached
            else:
                results = predict_future_risk(TARGET_PROVINCE, days_ahead)
                geometry = get_province_geometry(TARGET_PROVINCE)
                surface, bounds = _risk_surface(results, geometry, grid_size=320)
                self._forecast_cache[cache_key] = (
                    time.monotonic(),
                    results,
                    surface,
                    bounds,
                )
            self.root.after(0, self._render_succeeded, results, surface, bounds, days_ahead)
        except Exception as error:
            logger.exception("No se pudo renderizar el mapa de escritorio")
            self.root.after(0, self._render_failed, str(error))

    def _render_succeeded(
        self,
        results: list[dict[str, Any]],
        surface: np.ndarray,
        bounds: list[list[float]],
        days_ahead: int,
    ) -> None:
        self._clear_map_layers()
        self._map_bounds = bounds
        self.center_button.configure(state="normal")
        if not self._map_view_initialized:
            self._center_map()
        self._draw_surface(surface, bounds)
        self._draw_markers(results)
        target = date.today() + timedelta(days=days_ahead)
        self.status.set(f"{len(results)} municipios · {target.isoformat()}")
        self.render_button.configure(state="normal")

    def _clear_map_layers(self) -> None:
        self.map_widget.clear_surface_overlay()
        self.map_widget.delete_all_marker()
        self.map_widget.delete_all_polygon()

    def _center_map(self) -> None:
        if self._map_bounds is None:
            return
        self.map_widget.update_idletasks()
        min_lat, min_lon = self._map_bounds[0]
        max_lat, max_lon = self._map_bounds[1]
        zoom = _fit_zoom(
            self._map_bounds,
            self.map_widget.winfo_width(),
            self.map_widget.winfo_height(),
            tile_size=self.map_widget.tile_size,
            min_zoom=self.map_widget.min_zoom,
            max_zoom=self.map_widget.max_zoom,
        )
        zoom_changed = round(self.map_widget.zoom) != round(zoom)
        self.map_widget.set_position((min_lat + max_lat) / 2, (min_lon + max_lon) / 2)
        self.map_widget.set_zoom(zoom)
        if not zoom_changed:
            self.map_widget.draw_move()
        self._map_view_initialized = True

    def _draw_surface(self, surface: np.ndarray, bounds: list[list[float]]) -> None:
        self.map_widget.set_surface_overlay(surface, bounds)

    def _marker_icon(self, color: str) -> ImageTk.PhotoImage:
        icon = self._marker_icons.get(color)
        if icon is None:
            image = Image.new("RGBA", (12, 12), (0, 0, 0, 0))
            ImageDraw.Draw(image).ellipse((1, 1, 10, 10), fill=color, outline="#263238", width=1)
            icon = ImageTk.PhotoImage(image)
            self._marker_icons[color] = icon
        return icon

    def _draw_markers(self, results: list[dict[str, Any]]) -> None:
        for item in results:
            risk_id = int(item["risk_level_id"])
            marker = self.map_widget.set_marker(
                float(item["lat"]),
                float(item["lon"]),
                icon=self._marker_icon(RISK_COLORS[risk_id]),
                icon_anchor="center",
                command=self._marker_selected,
            )
            marker.risk_data = item

    def _marker_selected(self, marker: Any) -> None:
        item = getattr(marker, "risk_data", None)
        if not item:
            return
        self.info.set(
            f"{item['municipio']}\n"
            f"Riesgo: {item['risk_label']} ({item['confidence']:.2f})\n"
            f"Temperatura: {item['temperature_2m']} °C\n"
            f"Humedad: {item['relative_humidity_2m']} %\n"
            f"Viento: {item['wind_speed_10m']} km/h\n"
            f"Precipitación: {item['precipitation']} mm\n"
            f"Prob. lluvia: {item['precipitation_probability']} %"
        )

    def _render_failed(self, error: str) -> None:
        self.status.set("No se pudo renderizar el mapa.")
        self.render_button.configure(state="normal")
        messagebox.showerror("Error", error)


def _initial_load_worker(result_queue: queue.Queue[tuple[str, Any]]) -> None:
    """Calculate the current map before exposing the desktop interface."""
    try:
        message = "Calculando la predicción actual de Misiones..."
        logger.info(message)
        result_queue.put(("status", message))
        results = predict_risk(TARGET_PROVINCE)

        message = "Cargando los límites oficiales de Misiones..."
        logger.info(message)
        result_queue.put(("status", message))
        geometry = get_province_geometry(TARGET_PROVINCE)

        message = "Calculando la superficie interpolada de riesgo..."
        logger.info(message)
        result_queue.put(("status", message))
        surface, bounds = _risk_surface(results, geometry, grid_size=320)
        result_queue.put(("success", (results, surface, bounds)))
        logger.info("Predicción actual lista: %d municipios.", len(results))
    except Exception as error:
        logger.exception("No se pudo preparar la predicción inicial")
        result_queue.put(("error", str(error)))


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    root = tk.Tk()
    root.withdraw()

    loading = tk.Toplevel(root)
    loading.title(f"Fire Risk Predictor - {TARGET_PROVINCE}")
    loading.geometry("470x170")
    loading.resizable(False, False)
    loading.protocol("WM_DELETE_WINDOW", root.destroy)
    loading_status = tk.StringVar(value="Iniciando...")
    ttk.Label(loading, text="Cargando...", font=("TkDefaultFont", 18, "bold")).pack(pady=(28, 8))
    ttk.Label(loading, textvariable=loading_status, wraplength=420, justify="center").pack(padx=20)
    loading.update_idletasks()
    loading.geometry(
        f"+{(loading.winfo_screenwidth() - loading.winfo_width()) // 2}"
        f"+{(loading.winfo_screenheight() - loading.winfo_height()) // 2}"
    )

    result_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
    threading.Thread(target=_initial_load_worker, args=(result_queue,), daemon=True).start()

    app_holder: dict[str, FireRiskDesktopApp] = {}

    def poll_initial_load() -> None:
        try:
            while True:
                event, payload = result_queue.get_nowait()
                if event == "status":
                    loading_status.set(str(payload))
                elif event == "success":
                    results, surface, bounds = payload
                    loading.destroy()
                    root.deiconify()
                    app = FireRiskDesktopApp(root)
                    app_holder["app"] = app
                    app._render_succeeded(results, surface, bounds, 0)
                    return
                elif event == "error":
                    loading_status.set(f"Error al cargar: {payload}")
                    messagebox.showerror("No se pudo iniciar la aplicación", str(payload), parent=loading)
                    root.destroy()
                    return
        except queue.Empty:
            pass
        root.after(50, poll_initial_load)

    root.after(50, poll_initial_load)
    root.mainloop()


if __name__ == "__main__":
    main()
