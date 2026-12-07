import matplotlib.pyplot as plt
from pathlib import Path

def plot_results(results: list[dict], out_path: str):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 6))
    for r in results:
        plt.plot(r["history"], label=r["method"], linewidth=2)
    plt.xlabel("Количество обученных моделей")
    plt.ylabel("Лучший PR-AUC (чем выше, тем лучше)")
    plt.title("Сравнение методов подбора гиперпараметров")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()