import json
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .metric_strategies import AveragePrecisionMetricStrategy, MetricStrategy
from .split_strategies import SplitStrategy
from .threshold_optimization_strategies import ThresholdOptimizationPipeline

optuna.logging.set_verbosity(optuna.logging.WARNING)


class LogisticRegressionPipeline:
    """
    Implementação do pipeline de ajuste da Regressão Logística (modelo baseline),
    espelhando o protocolo metodológico do XGBoostPipeline.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        columns: list[str],
        nominal_features: list[str],
        ordinal_features: list[str],
        mapping_ordinal_features: dict[str, dict],
        split_strategy: SplitStrategy,
        target_column_name: str = "target",
        output_dir: str = None,
        optuna_objective_metric_strategy: MetricStrategy = None,
        optuna_direction: str = "maximize",
        n_trials_optuna: int = 30,
        c_limits: tuple[float, float] = (1e-4, 1e2),
        scale_pos_weight_limits: tuple[float, float] = (0.8, 1.2),
        max_iter: int = 1000,
        solver: str = "lbfgs",
        eval_threshold: float = 0.5,
        threshold_optimization_strategy: ThresholdOptimizationPipeline = None,
        random_state: int = 42,
    ) -> None:
        """
        Args:
            data (pd.DataFrame): DataFrame original com os dados a serem utilizados.
            columns (list[str]): Lista com as colunas a serem utilizadas para o ajuste.
            nominal_features (list[str]): Lista com as colunas categóricas nominais.
            ordinal_features (list[str]): Lista com as colunas categóricas ordinais.
            mapping_ordinal_features (dict[str, dict]): Mapeamento dos valores de cada coluna ordinal.
            split_strategy (SplitStrategy): Estratégia para divisão dos dados em treino, validação e teste.
            target_column_name (str): Nome da coluna com a target.
            output_dir (str): Nome do diretório para salvar os resultados.
            optuna_objective_metric_strategy (MetricStrategy): Estratégia para a métrica otimizada pelo Optuna.
            optuna_direction (str): Direção da otimização ("maximize" ou "minimize").
            n_trials_optuna (int): Número de tentativas do Optuna.
            c_limits (tuple[float, float]): Limites de busca em escala log para o inverso da regularização C.
            scale_pos_weight_limits (tuple[float, float]): Limites multiplicativos do peso da classe positiva.
            max_iter (int): Número máximo de iterações do solver da regressão logística.
            solver (str): Solver utilizado pela regressão logística (ex: "lbfgs").
            eval_threshold (float): Limiar de classificação padrão caso não haja otimização de limiar.
            threshold_optimization_strategy (ThresholdOptimizationPipeline): Estratégia para otimização do limiar.
            random_state (int): Semente aleatória para reprodutibilidade.
        """
        self.data = data.copy()
        self.columns = columns

        # DataFrames de covariáveis e target
        self.X = None
        self.y = None

        # Dados de treino, validação e teste
        self.train_and_val_data = None
        self.train_data = None
        self.val_data = None
        self.test_data = None

        # Resultados do treinamento
        self.best_hyperparams = None
        self.best_model = None
        self.model_results = None
        self.coefficients_df = None

        # Configurações gerais
        self.target_column_name = target_column_name
        self.output_dir = output_dir
        self.eval_threshold = eval_threshold
        self.threshold_optimization_strategy = threshold_optimization_strategy
        self.random_state = random_state

        # Configurações de pré-processamento e split
        self.nominal_features = nominal_features
        self.ordinal_features = ordinal_features
        self.mapping_ordinal_features = mapping_ordinal_features
        self.split_strategy = split_strategy

        # Configurações de tunagem e modelo
        self.optuna_objective_metric_strategy = (
            optuna_objective_metric_strategy
            if optuna_objective_metric_strategy is not None
            else AveragePrecisionMetricStrategy()
        )
        self.optuna_direction = optuna_direction
        self.n_trials_optuna = n_trials_optuna
        self.c_limits = c_limits
        self.scale_pos_weight_limits = scale_pos_weight_limits
        self.max_iter = max_iter
        self.solver = solver

    def run_pipeline(self) -> None:
        """
        Função principal de execução do pipeline.
        """
        # Se já existir a pasta com resultados salvos, carrega os resultados e não reexecuta
        if self.output_dir and os.path.isdir(self.output_dir):
            results_path = os.path.join(self.output_dir, "model_results_test.json")
            if os.path.exists(results_path):
                with open(results_path, "r") as f:
                    self.model_results = json.load(f)
                print(f"Diretório já existente ({self.output_dir}). Resultados carregados do disco.")
                return

        if self.output_dir:
            os.makedirs(self.output_dir, exist_ok=True)

        # Limpeza dos dados e formatação das colunas
        self.clean_data()
        self.format_columns()

        # Divisão temporal dos dados em treino, validação e teste
        self.split_data()

        # Tunagem dos hiperparâmetros (C e peso da classe positiva) na validação
        self.tune_hyperparams()
        self.optimize_threshold()
        self.save_best_hyperparams()

        # Ajuste final do melhor modelo em (treino + validação)
        self.fit_best_model()

        # Avaliação do melhor modelo na validação e no teste
        self.eval_best_model()

        # Extração e salvamento dos coeficientes (log-odds e odds ratios)
        self.extract_coefficients()

        print("Pipeline da Regressão Logística concluído.")

    def clean_data(self) -> None:
        """
        Separa os dados em features e target, removendo registros com target nula.
        """
        print("=" * 100)
        print("Filtrando dataset...")

        self.data = self.data[~self.data[self.target_column_name].isna()]
        self.X = self.data[self.columns].copy()
        self.y = self.data[self.target_column_name].copy()

        print("Dataset filtrado.")

    def format_columns(self) -> None:
        """
        Converte colunas nominais em one-hot (preservando indicador de NaN)
        e colunas ordinais em valores numéricos conforme mapeamento.
        """
        print("=" * 100)
        print("Realizando conversões de colunas...")

        for each_nominal_column in self.nominal_features:
            one_hot = pd.get_dummies(
                self.X[each_nominal_column],
                prefix=each_nominal_column,
                dummy_na=True,
                dtype=int,
            )

            col_nan_name = f"{each_nominal_column}_nan"
            if col_nan_name in one_hot.columns and one_hot[col_nan_name].sum() == 0:
                one_hot.drop(col_nan_name, axis=1, inplace=True)

            self.X = pd.concat([self.X, one_hot], axis=1)
            self.X.drop(each_nominal_column, axis=1, inplace=True)

        for each_ordinal_column in self.ordinal_features:
            backup = self.X[each_ordinal_column].copy()
            mapping = self.mapping_ordinal_features[each_ordinal_column]

            self.X[each_ordinal_column] = self.X[each_ordinal_column].map(mapping)

            keys_mapped_to_nan = [k for k, v in mapping.items() if pd.isna(v)]
            n_intentional_nans = backup.isin(keys_mapped_to_nan).sum()
            n_original_nans = backup.isna().sum()
            n_final_nans = self.X[each_ordinal_column].isna().sum()

            assert n_final_nans == (
                n_original_nans + n_intentional_nans
            ), f"Conversão de {each_ordinal_column} falhou."

        print("Conversões de colunas concluídas.")

    def split_data(self) -> None:
        """
        Divide os dados em conjuntos de treino final, treino interno, validação e teste.
        """
        print("=" * 100)
        print("Separando dados...")

        (
            X_train_and_val,
            y_train_and_val,
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
        ) = self.split_strategy.split(self.data, self.X, self.y)

        print("=== Shapes ===:")
        print("-- X_train_and_val: ", X_train_and_val.shape)
        print("-- y_train_and_val: ", y_train_and_val.shape)
        print("-- X_train: ", X_train.shape)
        print("-- y_train: ", y_train.shape)
        print("-- X_val: ", X_val.shape)
        print("-- y_val: ", y_val.shape)
        print("-- X_test: ", X_test.shape)
        print("-- y_test: ", y_test.shape)

        self.train_and_val_data = (X_train_and_val, y_train_and_val)
        self.train_data = (X_train, y_train)
        self.val_data = (X_val, y_val)
        self.test_data = (X_test, y_test)

        print("Separação dos dados concluída.")

    def _build_preprocessor(self) -> Pipeline:
        """
        Constrói o pré-processador ajustado apenas no treino (evitando data leakage):
        - SimpleImputer com mediana + indicadores binários de ausência (add_indicator=True),
          preservando o sinal informativo dos valores ausentes (ex: FATOR_RISC, comorbidades).
        - StandardScaler para padronização necessária à regularização L2.
        """
        return Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        add_indicator=True,
                        keep_empty_features=True,
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )

    def _build_model_pipeline(self, c_value: float, scale_pos_weight: float) -> Pipeline:
        """
        Constrói o pipeline completo (pré-processamento + Regressão Logística).
        """
        return Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        add_indicator=True,
                        keep_empty_features=True,
                    ),
                ),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=c_value,
                        class_weight={0: 1.0, 1: scale_pos_weight},
                        solver=self.solver,
                        max_iter=self.max_iter,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def objective(
        self,
        trial: optuna.trial.Trial,
        X_train_prep: np.ndarray,
        y_train: np.ndarray,
        X_val_prep: np.ndarray,
        y_val: np.ndarray,
        weight_class_1: float,
    ) -> float:
        """
        Função objetivo do Optuna para tunagem de C e scale_pos_weight na validação.
        """
        c_value = trial.suggest_float("C", self.c_limits[0], self.c_limits[1], log=True)
        scale_pos_weight = trial.suggest_float(
            "scale_pos_weight",
            self.scale_pos_weight_limits[0] * weight_class_1,
            self.scale_pos_weight_limits[1] * weight_class_1,
        )

        model = LogisticRegression(
            C=c_value,
            class_weight={0: 1.0, 1: scale_pos_weight},
            solver=self.solver,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        model.fit(X_train_prep, y_train)

        y_proba = model.predict_proba(X_val_prep)[:, 1]
        score = self.optuna_objective_metric_strategy.calculate_metric(y_val, y_proba)

        return float(score)

    def tune_hyperparams(self) -> None:
        """
        Realiza a tunagem dos hiperparâmetros (C e peso da classe positiva) via Optuna.
        """
        print("=" * 100)
        print("Tunando hiperparâmetros da Regressão Logística...")

        counts_classes = np.bincount(self.train_data[1].astype(int))
        negatives = counts_classes[0]
        positives = counts_classes[1]
        weight_class_1 = negatives / positives

        # Ajusta o pré-processador uma única vez no conjunto de treino interno (zero leakage)
        preprocessor = self._build_preprocessor()
        X_train_prep = preprocessor.fit_transform(self.train_data[0])
        X_val_prep = preprocessor.transform(self.val_data[0])
        y_train = self.train_data[1].to_numpy()
        y_val = self.val_data[1].to_numpy()

        study = optuna.create_study(
            direction=self.optuna_direction,
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )

        study.optimize(
            lambda trial: self.objective(
                trial, X_train_prep, y_train, X_val_prep, y_val, weight_class_1
            ),
            n_trials=self.n_trials_optuna,
            show_progress_bar=False,
        )

        self.best_hyperparams = study.best_params.copy()
        self.best_hyperparams["solver"] = self.solver
        self.best_hyperparams["max_iter"] = self.max_iter

        print(f"Melhor Score na validação: {study.best_value:.4f}")
        print("Melhores Hiperparâmetros:")
        print("=" * 50)
        for key, value in self.best_hyperparams.items():
            print(f"  {key}: {value}")
        print("Tunagem concluída.")

    def optimize_threshold(self) -> None:
        """
        Treina um pipeline temporário apenas no conjunto de treino interno para definir
        o limiar ótimo de classificação de forma justa no conjunto de validação.
        """
        if not self.threshold_optimization_strategy:
            return

        print("=" * 100)
        temp_model = self._build_model_pipeline(
            c_value=self.best_hyperparams["C"],
            scale_pos_weight=self.best_hyperparams["scale_pos_weight"],
        )
        temp_model.fit(self.train_data[0], self.train_data[1])

        self.eval_threshold = float(
            self.threshold_optimization_strategy.run(
                temp_model,
                self.val_data[0],
                self.val_data[1],
            )
        )
        self.best_hyperparams["eval_threshold"] = self.eval_threshold

        print(f"Limiar definido: {self.eval_threshold:.4f}")

    def save_best_hyperparams(self) -> None:
        """
        Salva os melhores hiperparâmetros em arquivo JSON.
        """
        if self.output_dir:
            params_to_save = {
                k: (
                    int(v)
                    if isinstance(v, np.integer)
                    else float(v)
                    if isinstance(v, np.floating)
                    else v
                )
                for k, v in self.best_hyperparams.items()
            }
            hyperparams_save_path = os.path.join(self.output_dir, "best_hyperparams.json")
            try:
                with open(hyperparams_save_path, "w") as f:
                    json.dump(params_to_save, f, indent=4)
                print("-> Hiperparâmetros salvos em:", hyperparams_save_path)
            except Exception as e:
                print("-> Erro ao salvar hiperparâmetros:", e)

    def fit_best_model(self) -> None:
        """
        Ajusta o pipeline final com os melhores hiperparâmetros no conjunto de retreino (4 estações anteriores).
        """
        print("=" * 100)
        print("Iniciando treinamento do modelo final (Regressão Logística)...")

        best_model = self._build_model_pipeline(
            c_value=self.best_hyperparams["C"],
            scale_pos_weight=self.best_hyperparams["scale_pos_weight"],
        )
        best_model.fit(self.train_and_val_data[0], self.train_and_val_data[1])

        self.best_model = best_model

        if self.output_dir:
            model_save_path = os.path.join(self.output_dir, "best_model.pkl")
            try:
                with open(model_save_path, "wb") as f:
                    pickle.dump(self.best_model, f)
                print("Modelo salvo em:", model_save_path)
            except Exception as e:
                print("Erro ao salvar modelo:", e)

        print("Treinamento final concluído.")

    def calculate_stats_results(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        y_proba_true: np.ndarray,
        y_pred: np.ndarray,
        dataset_name: str,
    ) -> None:
        """
        Calcula, exibe e salva as métricas de avaliação do modelo.
        """
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        cross_entropy = log_loss(y_true, y_proba)
        auc_score = roc_auc_score(y_true, y_proba_true)
        ap = average_precision_score(y_true, y_proba_true)

        print(f"--- Resultados ({dataset_name}) ---")
        print(f"Acurácia:           {accuracy:.4f}")
        print(f"Precisão:           {precision:.4f}")
        print(f"Recall:             {recall:.4f}")
        print(f"F1-Score:           {f1:.4f}")
        print(f"Cross Entropy Loss: {cross_entropy:.4f}")
        print(f"AUC Score:          {auc_score:.4f}")
        print(f"Average Precision:  {ap:.4f}")

        model_results = {
            "acuracia": float(accuracy),
            "precisao": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "cross_entropy": float(cross_entropy),
            "auc_score": float(auc_score),
            "ap": float(ap),
        }

        if dataset_name == "test":
            self.model_results = model_results

        if self.output_dir:
            results_save_path = os.path.join(
                self.output_dir, f"model_results_{dataset_name}.json"
            )
            try:
                with open(results_save_path, "w") as f:
                    json.dump(model_results, f, indent=4)
                print("-> Resultados do modelo salvos em:", results_save_path)
            except Exception as e:
                print("-> Erro ao salvar resultados:", e)

    def plot_confusion_matrix(self, y_pred: np.ndarray) -> None:
        """
        Calcula, plota e salva a matriz de confusão no conjunto de teste.
        """
        cm = confusion_matrix(self.test_data[1], y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["0", "1"])

        fig, ax = plt.subplots(figsize=(3, 3))
        disp.plot(
            cmap=plt.cm.Blues,
            xticks_rotation="horizontal",
            ax=ax,
            colorbar=False,
        )
        ax.set_title("Matriz de confusão (RL)")

        if self.output_dir:
            matrix_save_path = os.path.join(self.output_dir, "confusion_matrix.png")
            try:
                fig.savefig(matrix_save_path, bbox_inches="tight")
                print("-> Matriz de confusão salva em", matrix_save_path)
            except Exception as e:
                print("-> Erro ao salvar a matriz de confusão:", e)

        plt.show()
        plt.close(fig)

    def plot_probabilities_distributions(self, y_proba_true: np.ndarray) -> None:
        """
        Plota e salva as distribuições das probabilidades preditas para cada classe no teste.
        """
        proba_class_0 = y_proba_true[self.test_data[1] == 0]
        proba_class_1 = y_proba_true[self.test_data[1] == 1]

        bins = np.linspace(0, 1, 30)
        fig = plt.figure(figsize=(8, 5))

        plt.hist(
            proba_class_0,
            bins=bins,
            color="#0084B5",
            alpha=0.8,
            label="Classe 0",
            density=True,
        )
        plt.hist(
            proba_class_1,
            bins=bins,
            color="#D03642",
            alpha=0.8,
            label="Classe 1",
            density=True,
        )

        if self.threshold_optimization_strategy:
            threshold_label = f"Limiar otimizado ({self.eval_threshold:.2f})"
        else:
            threshold_label = f"Limiar padrão ({self.eval_threshold:.2f})"

        plt.axvline(
            x=self.eval_threshold,
            color="black",
            linestyle="--",
            linewidth=2,
            label=threshold_label,
        )

        plt.title("Distribuição de probabilidades por classe (Regressão Logística)")
        plt.xlabel("Probabilidade prevista (P[y=1])")
        plt.ylabel("Densidade")
        plt.legend()
        plt.grid(axis="y", alpha=0.5)

        if self.output_dir:
            distributions_save_path = os.path.join(
                self.output_dir, "probability_distribution.png"
            )
            try:
                fig.savefig(distributions_save_path, bbox_inches="tight")
                print("-> Distribuição de probabilidade salva em", distributions_save_path)
            except Exception as e:
                print("-> Erro ao salvar gráfico de distribuição de probabilidades:", e)

        plt.show()
        plt.close(fig)

    def eval_best_model(self) -> None:
        """
        Avalia o modelo final ajustado nos conjuntos de validação e teste.
        """
        print("=" * 100)

        y_proba_val = self.best_model.predict_proba(self.val_data[0])
        y_proba_val_true = y_proba_val[:, 1]
        y_pred_val = (y_proba_val_true >= self.eval_threshold).astype(int)

        y_proba_test = self.best_model.predict_proba(self.test_data[0])
        y_proba_test_true = y_proba_test[:, 1]
        y_pred_test = (y_proba_test_true >= self.eval_threshold).astype(int)

        print("=" * 100)
        self.calculate_stats_results(
            self.val_data[1], y_proba_val, y_proba_val_true, y_pred_val, "val"
        )
        self.calculate_stats_results(
            self.test_data[1], y_proba_test, y_proba_test_true, y_pred_test, "test"
        )
        print("=" * 100)

        self.plot_confusion_matrix(y_pred_test)
        self.plot_probabilities_distributions(y_proba_test_true)

    def extract_coefficients(self) -> pd.DataFrame:
        """
        Extrai e salva os coeficientes padronizados (log-odds) e Odds Ratios do modelo ajustado.
        """
        imputer = self.best_model.named_steps["imputer"]
        lr_model = self.best_model.named_steps["model"]

        feature_names = imputer.get_feature_names_out(self.train_and_val_data[0].columns)
        coefs = lr_model.coef_[0]

        df_coef = pd.DataFrame(
            {
                "feature": feature_names,
                "coef_padronizado": coefs,
                "abs_coef": np.abs(coefs),
                "odds_ratio_padronizado": np.exp(coefs),
            }
        ).sort_values("abs_coef", ascending=False)

        self.coefficients_df = df_coef

        if self.output_dir:
            coef_path = os.path.join(self.output_dir, "coefficients.csv")
            df_coef.to_csv(coef_path, index=False)
            print("-> Coeficientes salvos em:", coef_path)

        return df_coef
