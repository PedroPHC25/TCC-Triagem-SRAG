from abc import ABC, abstractmethod
from xgboost import XGBClassifier
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


class ThresholdOptimizationPipeline(ABC):
    """
    Interface para a otimização do limiar de decisão entre aprovados e reprovados.
    """

    def run(self, model: XGBClassifier, X_val: pd.DataFrame, y_val: pd.Series) -> float:
        """
        Método principal para otimizar o limiar de classificação.

        Args:
            model (XGBClassifier): Modelo tunado.
            X_val (pd.DataFrame): Conjunto das covariáveis de validação.
            y_val (pd.Series): Rótulos do conjunto de validação.

        Returns:
            float: Limiar otimizado.
        """
        # Calcula as predições para o conjunto de validação
        y_proba_val = model.predict_proba(X_val)[:, 1]

        # Calcula o melhor limiar com base na estratégia requerida
        best_threshold = self.calculate_best_threshold(y_val, y_proba_val)

        return best_threshold

    
    @abstractmethod
    def calculate_best_threshold(self, y_val: pd.Series, y_proba_val: np.ndarray) -> float:
        """
        Método com a estratégia para calcular o melhor limiar de classificação.

        Args:
            y_val (pd.Series): Rótulos do conjunto de validação.
            y_proba_val (np.ndarray): Predições para a classe positiva no conjunto de validação.

        Returns:
            float: Limiar otimizado.
        """
        ...


class F1ThresholdOptimization(ThresholdOptimizationPipeline):
    """
    Classe para otimizar o limiar de classificação com base no F1-Score.
    """

    def calculate_best_threshold(self, y_val: pd.Series, y_proba_val: np.ndarray) -> float:
        # Encontra os pontos da curva precision-recall
        precisions, recalls, thresholds = precision_recall_curve(y_val, y_proba_val)

        # Calcula o F1 para cada limiar
        numerator = 2 * precisions * recalls
        denominator = precisions + recalls

        f1_scores = np.divide(numerator, denominator, out = np.zeros_like(numerator), where = denominator != 0)

        # Remove o último elemento para alinhar com os limiares
        f1_scores = f1_scores[:-1]

        # Pega o limiar com maior score
        ix = np.argmax(f1_scores)
        best_threshold = thresholds[ix]
        best_score = f1_scores[ix]
        
        print(f"Melhor F1-Score na validação: {best_score:.4f}")

        return best_threshold
    

class ROCThresholdOptimization(ThresholdOptimizationPipeline):
    """
    Classe para otimizar o limiar de classificação com base na estatística J de Youden da curva ROC.
    """

    def calculate_best_threshold(self, y_val: pd.Series, y_proba_val: np.ndarray) -> float:
        # Calcula os pontos da curva ROC
        fpr, tpr, thresholds = roc_curve(y_val, y_proba_val)

        # J de Youden: TPR - FPR
        j_scores = tpr - fpr

        # Encontrando o índice de maior J
        ix = np.argmax(j_scores)
        best_threshold = thresholds[ix]
        best_score = j_scores[ix]

        print(f"Melhor J-Score: {best_score:.4f}")
        
        return best_threshold