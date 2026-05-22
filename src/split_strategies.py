from abc import ABC, abstractmethod
import pandas as pd
from sklearn.model_selection import train_test_split

class SplitStrategy(ABC):
    """
    Interface da estratégia de split dos dados em treino, validação e teste.
    """
    @abstractmethod
    def split(self, data: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame,
                                                                                pd.Series,
                                                                                pd.DataFrame,
                                                                                pd.Series,
                                                                                pd.DataFrame,
                                                                                pd.Series,
                                                                                pd.DataFrame,
                                                                                pd.Series]:
        """
        Divide o conjunto de dados em conjuntos de treino, validação e teste.
        
        Args:
            data (pd.DataFrame): DataFrame com todos os dados (features, target e auxiliares).
            X (pd.DataFrame): DataFrame apenas com as features.
            y (pd.Series): Série apenas com a target.

        Returns:
            tuple: (X_train_and_val, y_train_and_val, X_train, y_train, X_val, y_val, X_test, y_test)
        """
        ...


class WalkForwardSeasonSplitStrategy(SplitStrategy):
    """
    Deduz automaticamente os conjuntos de treino e validação a partir do ano e estação de teste,
    deslizando janelas de 4 estações (1 ano completo) para trás.
    """
    def __init__(
            self,
            test_year: int,
            test_season: str,
            train_seasons_count: int = 4,
            val_seasons_count: int = 1,
            year_col: str = "ANO_CLIMATOLOGICO",
            season_col: str = "ESTACAO_ANO"
        ) -> None:

        self.test_year = test_year
        self.test_season = test_season
        self.train_seasons_count = train_seasons_count
        self.val_seasons_count = val_seasons_count
        self.year_col = year_col
        self.season_col = season_col

        # Ordem das estações
        self.seasons_order = ["Verão", "Outono", "Inverno", "Primavera"]

        if self.test_season not in self.seasons_order:
            raise ValueError(f"Estação de teste inválida. Use uma de: {self.seasons_order}")
        
        self._calculate_periods()


    def _obtain_past_period(self, base_year: int, base_season_index: int, steps_back: int) -> tuple[int, str]:
        """
        Calcula matematicamente o ano e a estação voltando 'X' passos no tempo.
        """
        new_index = (base_season_index - steps_back) % 4
        new_year = base_year + (base_season_index - steps_back) // 4

        return (new_year, self.seasons_order[new_index])
    

    def _calculate_periods(self) -> None:
        """
        Gera as listas de tuplas (Ano, Estação) para cada conjunto.
        """
        idx = self.seasons_order.index(self.test_season)

        # Teste
        self.test_periods = [(self.test_year, self.test_season)]

        # Treino final (retreino): X estações imediatamente anteriores ao teste
        self.final_train_periods = [
            self._obtain_past_period(self.test_year, idx, i)
            for i in range(self.train_seasons_count, 0, -1)
        ]

        # Validação: V estações imediatamente anteriores ao teste
        self.val_periods = [
            self._obtain_past_period(self.test_year, idx, i)
            for i in range(self.val_seasons_count, 0, -1)
        ]

        # Treino interno: T estações anteriores à validação
        upper_bound = self.val_seasons_count + self.train_seasons_count
        lower_bound = self.val_seasons_count

        self.train_periods = [
            self._obtain_past_period(self.test_year, idx, i)
            for i in range(upper_bound, lower_bound, -1)
        ]

        print("Estações de cada conjunto:")
        print("--> Teste:", self.test_periods)
        print("--> Retreino:", self.final_train_periods)
        print("--> Validação:", self.val_periods)
        print("--> Treino:", self.train_periods)

    
    def _create_mask(self, data: pd.DataFrame, periods: list[tuple[int, str]]) -> pd.Series:
        """
        Cria uma máscara booleana a partir de uma lista de tuplas (Ano, Estação).
        """
        mask = pd.Series(False, index = data.index)

        for year, season in periods:
            mask |= (data[self.year_col] == year) & (data[self.season_col] == season)

        return mask
    

    def split(self, data: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame,
                                                                                pd.Series,
                                                                                pd.DataFrame,
                                                                                pd.Series,
                                                                                pd.DataFrame,
                                                                                pd.Series,
                                                                                pd.DataFrame,
                                                                                pd.Series]:
        # Aplicando as máscaras booleanas
        mask_train = self._create_mask(data, self.train_periods)
        mask_val = self._create_mask(data, self.val_periods)
        mask_test = self._create_mask(data, self.test_periods)
        mask_final_train = self._create_mask(data, self.final_train_periods)

        # Retornando os recortes
        return (
            X[mask_final_train].copy(), y[mask_final_train].copy(),
            X[mask_train].copy(), y[mask_train].copy(),
            X[mask_val].copy(), y[mask_val].copy(),
            X[mask_test].copy(), y[mask_test].copy(),
        )