from abc import ABC, abstractmethod
import numpy as np
from sklearn.metrics import recall_score, average_precision_score

class MetricStrategy(ABC):
    """
    Interface para a estratégia de cálculo de métricas de desempenho.
    """
    @abstractmethod
    def calculate_metric(self, y_true: np.array, y_proba: np.array) -> float:
        """
        Método para calcular a métrica definida.

        Args:
            y_true (np.array): Rótulos verdadeiros.
            y_proba (np.array): Probabilidades preditas.

        Returns:
            float: A métrica calculada.
        """
        ...


class RecallMetricStrategy(MetricStrategy):
    """
    Estratégia da métrica de recall.
    """
    def __init__(self, threshold: float) -> None:
        """
        Args:
            threshold (float): Limiar para classificação positiva.
        """
        self.threshold = threshold

    def calculate_metric(self, y_true: np.array, y_proba: np.array) -> float:
        # Calculando as classes preditas
        y_pred = (y_proba >= self.threshold).astype(int)

        # Calculando e retornando o recall
        return recall_score(y_true, y_pred, zero_division = 0.0)
    

class AveragePrecisionMetricStrategy(MetricStrategy):
    """
    Estratégia da métrica de average precision.
    """
    def calculate_metric(self, y_true: np.array, y_proba: np.array) -> float:
        # Calculando e retornando o average precision
        return average_precision_score(y_true, y_proba)