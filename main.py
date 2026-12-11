"""Command-line interface for the fire risk predictor."""

import argparse
import logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predicción de riesgo de incendio por municipio")
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("train", help="Entrena el modelo con datos históricos")
    train.add_argument("--provincia", required=True)
    train.add_argument("--months", type=int, default=None, help="Usa una ventana móvil; si se omite, usa diciembre 2021-marzo 2022")
    train.add_argument("--start-date", default=None, help="Fecha inicial YYYY-MM-DD")
    train.add_argument("--end-date", default=None, help="Fecha final YYYY-MM-DD")
    train.add_argument("--max-locations", type=int, default=15)
    predict = subparsers.add_parser("predict", help="Predice el riesgo actual")
    predict.add_argument("--provincia", required=True)
    predict.add_argument("--output-json")
    predict.add_argument("--output-map")
    subparsers.add_parser("desktop", help="Abre la interfaz gráfica de escritorio")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args()
    if args.command == "train":
        from src.train import train_model

        kwargs = {"max_locations": args.max_locations}
        if args.months is not None:
            kwargs["months"] = args.months
        if args.start_date is not None:
            kwargs["start_date"] = args.start_date
        if args.end_date is not None:
            kwargs["end_date"] = args.end_date
        train_model(args.provincia, **kwargs)
    elif args.command == "predict":
        from src.predict import predict_risk

        results = predict_risk(args.provincia, args.output_json, args.output_map)
        logging.info("Se generaron %d predicciones.", len(results))
    else:
        try:
            from desktop_app import main as desktop_main
        except (ModuleNotFoundError, ImportError) as error:
            missing_module = getattr(error, "name", "")
            missing_gui_library = "tkinter" in str(error) or "libtk" in str(error)
            if missing_module in {"folium", "pandas", "numpy", "requests", "joblib", "pydantic", "sklearn", "branca", "tkintermapview"} or missing_gui_library:
                raise SystemExit(
                    "Falta una dependencia de ejecución. Para las librerías Python ejecutá:\n"
                    "  source .venv/bin/activate\n"
                    "  python -m pip install -r requirements.txt\n"
                    "  python main.py desktop\n\n"
                    "Si el error menciona libtk8.6.so, instalá la dependencia gráfica del sistema:\n"
                    "  sudo apt install python3-tk"
                ) from error
            raise
        desktop_main()


if __name__ == "__main__":
    main()
