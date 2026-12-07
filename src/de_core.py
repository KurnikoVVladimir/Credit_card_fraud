import logging
import numpy as np
from typing import Sequence, Callable

logger = logging.getLogger(__name__)

class DifferentialEvolution:
    def __init__(
        self,
        bounds: Sequence[tuple[float, float]],
        pop_size: int = 20,
        F: float = 0.6,
        CR: float = 0.8,
        max_iter: int = 40,
        seed: int | None = 42,
    ):
        self.bounds = np.array(bounds, dtype=float)
        self.dim = len(bounds)
        self.pop_size = pop_size
        self.F = F
        self.CR = CR
        self.max_iter = max_iter
        self.rng = np.random.default_rng(seed)

    def fit(self, objective_fn: Callable[[np.ndarray], float]) -> tuple[np.ndarray, float, list[float]]:
        low = self.bounds[:, 0]
        high = self.bounds[:, 1]
        population = self.rng.uniform(low, high, size=(self.pop_size, self.dim))
        fitness = np.array([objective_fn(ind) for ind in population])
        
        best_idx = int(np.argmin(fitness))
        best_vector = population[best_idx].copy()
        best_score = float(fitness[best_idx])
        history = [best_score]

        for _ in range(self.max_iter):
            for i in range(self.pop_size):
                candidates = [j for j in range(self.pop_size) if j != i]
                r1, r2, r3 = self.rng.choice(candidates, size=3, replace=False)
                
                mutant = population[r1] + self.F * (population[r2] - population[r3])
                mutant = np.clip(mutant, low, high)
                
                mask = self.rng.random(self.dim) < self.CR
                j_rand = self.rng.integers(0, self.dim)
                mask[j_rand] = True
                
                trial = np.where(mask, mutant, population[i])
                trial_score = objective_fn(trial)

                if trial_score < fitness[i]:
                    population[i] = trial
                    fitness[i] = trial_score
                    if trial_score < best_score:
                        best_score = trial_score
                        best_vector = trial.copy()

            history.append(best_score)
            logger.info(f"Поколение {_ + 1}/{self.max_iter}, лучший результат: {best_score:.4f}")

        return best_vector, best_score, history