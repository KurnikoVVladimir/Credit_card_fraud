import argparse
import logging
import sys
from pathlib import Path
from src.utils import load_config, load_and_prepare_data, run_de, run_grid, run_random
from src.model import FraudModel
from src.plotting import plot_results

def setup_logging(level: str, log_file: str):
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)]
    )

def main():
    parser = argparse.ArgumentParser(description="Подбор гиперпараметров для поиска мошенничества")
    parser.add_argument("--config", default="configs/de_lgbm.yaml", help="Путь к файлу конфигурации")
    parser.add_argument("--method", choices=["de", "grid", "random", "all"], default="all", help="Какой метод использовать")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config["logging"]["level"], config["logging"]["file"])

    print("Загружаем данные и готовим признаки...")
    X_train, y_train, X_val, y_val = load_and_prepare_data(config)
    base_model = FraudModel(config["model"].get("fixed_params", {}))

    results = []
    if args.method in ["de", "all"]:
        print("\nЗапускаем Дифференциальную эволюцию...")
        results.append(run_de(X_train, y_train, X_val, y_val, config["search_space"], config["de"], base_model))

    if args.method in ["grid", "all"]:
        print("\nЗапускаем Поиск по сетке...")
        results.append(run_grid(X_train, y_train, X_val, y_val, config["grid"], base_model))

    if args.method in ["random", "all"]:
        print("\nЗапускаем Случайный поиск...")
        results.append(run_random(X_train, y_train, X_val, y_val, config["search_space"], config["random"], base_model))

    print("\n--- Итоги работы ---")
    for res in results:
        print(f"[{res['method']}]")
        print(f"  Лучший PR-AUC: {res['score']:.4f}")
        print(f"  Подобранные параметры: {res['params']}")
        print()

    if args.method == "all":
        out_plot = "artifacts/convergence.png"
        plot_results(results, out_plot)
        print(f"График сходимости сохранен в {out_plot}")

if __name__ == "__main__":
    main()