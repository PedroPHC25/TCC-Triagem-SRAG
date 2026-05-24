import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
from optuna.pruners import MedianPruner
import os
from .metric_strategies import MetricStrategy
from sklearn.model_selection import train_test_split
from .threshold_optimization_strategies import ThresholdOptimizationPipeline
from .split_strategies import SplitStrategy
import json
import shap
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from scipy.stats import spearmanr
import pickle

optuna.logging.set_verbosity(optuna.logging.WARNING)


class XGBoostPipeline:
    """
    Implementação do pipeline de ajuste do XGBoost.
    """
    def __init__(self,
                 data: pd.DataFrame,
                 columns: list[str],
                 nominal_features: list[str],
                 ordinal_features: list[str],
                 mapping_ordinal_features: dict[str, dict],
                 split_strategy: SplitStrategy,
                 target_column_name: str = "target",
                 output_dir: str = None,
                 xgboost_early_stopping: str = "aucpr",
                 optuna_objective_metric_strategy: MetricStrategy = None,
                 optuna_direction: str = "maximize",
                 n_trials_optuna: int = 100,
                 scale_pos_weight_limits: tuple[float, float] = (0.8, 1.2),
                 max_depth_limits: tuple[int, int] = (1, 7),
                 gamma_lower_bound: float = 1e-2,
                 subsample_upper_bound: float = 0.9,
                 colsample_bytree_upper_bound: float = 1,
                 eval_threshold: float = 0.7,
                 threshold_optimization_strategy: ThresholdOptimizationPipeline = None,
                 calculate_shap: bool = True,
                 shap_background_size: int = None,
                 shap_train_val_eval_size: int = None,
                 shap_test_eval_size: int = None,
                 max_display_shap = None,
                 shap_eval_set: str = "test") -> None:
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
            xgboost_early_stopping (str): Métrica para o early stopping no conjunto de validação.
            optuna_objective_metric_strategy (MetricStrategy): Estratégia para a métrica a ser otimizada pelo Optuna.
            optuna_direction (str): Direção da otimização ("maximize" ou "minimize").
            n_trials_optuna (int): Número de tentativas do Optuna.
            scale_pos_weight_limits (tuple[float, float]): Limites multiplicativos do peso das classes positivas para o Optuna.
            max_depth_limits (tuple[int, int]): Limites de teste para a profundidade máxima das árvores.
            gamma_lower_bound (float): Limite inferior do hiperparâmetro gamma.
            subsample_upper_bound (float): Limite superior do hiperparâmetro subsample.
            colsample_bytree_upper_bound (float): Limite superior do hiperparâmetro colsample_bytree.
            eval_threshold (float): Limiar de classificação no teste.
            threshold_optimization_strategy (ThresholdOptimizationPipeline): Estratégia para otimização do limiar de classificação.
            calculate_shap (bool): Se deve realizar o cálculo dos valores SHAP.
            shap_background_size (int): Tamanho do background para o SHAP.
            shap_eval_size (int): Número de registros a terem os valores SHAP calculados.
            max_display_shap (int): Número máximo de features a ser exibido nos gráficos dos valores SHAP.
            shap_eval_set (str): Em qual conjunto de dados o SHAP deve ser avaliado ("test" ou "train_val").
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
        # Dicionário com os melhores hiperparâmetros
        self.best_hyperparams = None
        # Melhor modelo
        self.best_model = None
        # Dicionário com os resultados do melhor modelo
        self.model_results = None
        # Resultados do cálculo dos valores SHAP
        self.explainer = None
        self.shap_results = None

        # Nome da coluna com a target
        self.target_column_name = target_column_name

        # Diretório para salvar os resultados
        self.output_dir = output_dir
        # Limiar para cálculo das métricas no conjunto de teste
        self.eval_threshold = eval_threshold
        # Estratégia para otimização do limiar de classificação
        self.threshold_optimization_strategy = threshold_optimization_strategy

        self.max_depth_limits = max_depth_limits
        self.gamma_lower_bound = gamma_lower_bound
        self.subsample_upper_bound = subsample_upper_bound
        self.colsample_bytree_upper_bound = colsample_bytree_upper_bound

        self.nominal_features = nominal_features
        self.ordinal_features = ordinal_features
        self.mapping_ordinal_features = mapping_ordinal_features
        self.split_strategy = split_strategy
        self.xgboost_early_stopping = xgboost_early_stopping
        self.optuna_objective_metric_strategy = optuna_objective_metric_strategy
        self.optuna_direction = optuna_direction
        self.n_trials_optuna = n_trials_optuna
        self.scale_pos_weight_limits = scale_pos_weight_limits

        self.calculate_shap = calculate_shap
        self.shap_background_size = shap_background_size
        self.shap_train_val_eval_size = shap_train_val_eval_size
        self.shap_test_eval_size = shap_test_eval_size
        self.max_display_shap = max_display_shap
        self.shap_eval_set = shap_eval_set


    def run_pipeline(self) -> None:
        """
        Função principal de execução do pipeline.
        """
        # Se já existir a pasta para salvar os resultados, não faz nada
        if self.output_dir and os.path.isdir(self.output_dir):
            return

        # Cria o diretório para salvar os dados
        if self.output_dir:
            os.makedirs(self.output_dir, exist_ok = False)

        # Limpeza dos dados e filtragem das colunas
        self.clean_data()
        self.format_columns()

        # Divisão dos dados em treino, teste e validação
        self.split_data()

        # Tunagem dos hiperparâmetros
        self.tune_hyperparams()
        self.save_best_hyperparams()
        self.optimize_threshold()

        # Ajuste final do melhor modelo
        self.fit_best_model()

        # Avaliação do melhor modelo no conjunto de teste
        self.eval_best_model()

        # Cálculo dos valores SHAP
        if self.calculate_shap:
            self.apply_shap()

        print("Pipeline concluído.")


    def clean_data(self) -> None:
        """
        Método para realizar a separação dos dados em features e target, limpando as colunas desnecessárias.
        """
        print("="*100)
        print("Filtrando dataset...")

        # Removendo registros cuja target seja nula
        self.data = self.data[~self.data[self.target_column_name].isna()]

        # Separando as features e o target
        self.X = self.data[self.columns].copy()
        self.y = self.data[self.target_column_name].copy()

        print("Dataset filtrado.")


    def format_columns(self) -> None:
        """
        Método para realizar a conversão de colunas nominais e ordinais em valores numéricos.
        Converte colunas nominais para o formato one-hot e as ordinais para valores inteiros.
        """
        print("="*100)
        print("Realizando conversões de colunas...")

        # Transformando as colunas nominais em one-hot
        for each_nominal_column in self.nominal_features:
            # Se for binária, gera apenas 1 coluna
            one_hot = pd.get_dummies(
                self.X[each_nominal_column],
                prefix = each_nominal_column,
                dummy_na = True,
                dtype = int
            )

            # Se a coluna _nan for criada mas estiver inteiramente vazia, remove ela para limpar a matriz
            col_nan_name = f"{each_nominal_column}_nan"

            if col_nan_name in one_hot.columns and one_hot[col_nan_name].sum() == 0:
                one_hot.drop(col_nan_name, axis = 1, inplace = True)

            self.X = pd.concat([self.X, one_hot], axis = 1)
            self.X.drop(each_nominal_column, axis = 1, inplace = True)

        # Transformando as colunas ordinais em valores numéricos
        for each_ordinal_column in self.ordinal_features:
            backup = self.X[each_ordinal_column].copy()
            mapping = self.mapping_ordinal_features[each_ordinal_column]

            # Realiza o mapeamento
            self.X[each_ordinal_column] = self.X[each_ordinal_column].map(mapping)

            # Verificação de segurança para garantir que os nomes da categorias não estavam errados no mapping 
            # e não geraram NaNs extras
            # Se tiver alguma categoria na base que vai virar NaN, contabiliza elas

            # Identifica quais chaves no mapping levam a NaN intencionalmente
            keys_mapped_to_nan = [k for k, v in mapping.items() if pd.isna(v)]
            # Conta quantas vezes essas chaves aparecem na coluna original
            n_intentional_nans = backup.isin(keys_mapped_to_nan).sum()
            # Conta quantos NaNs existiam originalmente
            n_original_nans = backup.isna().sum()
            # Conta quantos NaNs temos agora no final
            n_final_nans = self.X[each_ordinal_column].isna().sum()

            # Verifica se a conta fecha
            assert n_final_nans == (n_original_nans + n_intentional_nans), f"Conversão de {each_ordinal_column} falhou."

        print("Conversões de colunas concluídas.")


    def split_data(self) -> None:
        """
        Método para realizar a separação dos dados em treino, validação e teste.
        """
        print("="*100)
        print("Separando dados...")

        # Utiliza a estratégia fornecida para realizar a separação
        X_train_and_val, y_train_and_val, X_train, y_train, X_val, y_val, X_test, y_test = self.split_strategy.split(
            self.data,
            self.X,
            self.y
        )

        print("=== Shapes ===:")
        print("-- X_train_and_val: ", X_train_and_val.shape)
        print("-- y_train_and_val: ", y_train_and_val.shape)
        print("-- X_train: ", X_train.shape)
        print("-- y_train: ", y_train.shape)
        print("-- X_val: ", X_val.shape)
        print("-- y_val: ", y_val.shape)
        print("-- X_test: ", X_test.shape)
        print("-- y_test: ", y_test.shape)

        # Salvando os resultados
        self.train_and_val_data = (X_train_and_val, y_train_and_val)
        self.train_data = (X_train, y_train)
        self.val_data = (X_val, y_val)
        self.test_data = (X_test, y_test)

        print("Separação dos dados concluída.")


    def objective(self, trial: optuna.trial.Trial, weight_class_1: float) -> float:
        """
        Função objetivo do Optuna.
        
        Args:
            trial (optuna.trial.Trial): Tentativa do Optuna.
            weight_class_1 (float): Peso base para a classe positiva.

        Returns:
            float: Score da tentativa.
        """
        # Parâmetros do modelo
        params = {
            "objective": "binary:logistic",
            "eval_metric": self.xgboost_early_stopping,
            "random_state": 42,
            "booster": "gbtree",
            "n_estimators": 1000,
            "early_stopping_rounds": 30,

            # Parâmetros a otimizar
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log = True),
            "max_depth": trial.suggest_int("max_depth", *self.max_depth_limits),
            "gamma": trial.suggest_float("gamma", self.gamma_lower_bound, 1.0, log = True),
            "min_child_weight": trial.suggest_int("min_child_weight", 5, 10),
            "subsample": trial.suggest_float("subsample", 0.5, self.subsample_upper_bound),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, self.colsample_bytree_upper_bound),
        }

        # Peso da classe positiva
        scale_pos_weight = trial.suggest_float("scale_pos_weight",
                                               self.scale_pos_weight_limits[0] * weight_class_1,
                                               self.scale_pos_weight_limits[1] * weight_class_1)
        
        # Adicionando o peso aos parâmetros
        params["scale_pos_weight"] = scale_pos_weight

        # Treinando o modelo
        model = xgb.XGBClassifier(**params)

        model.fit(self.train_data[0],
                  self.train_data[1],
                  eval_set = [self.val_data],
                  verbose = False)

        # Se não tiver estratégia definida, usa a própria medida de early stopping
        if self.optuna_objective_metric_strategy is None:
            score = model.best_score
        # Se tiver, calcula as predições e usa a estratégia
        else:
            y_proba = model.predict_proba(self.val_data[0])[:, 1]
            score = self.optuna_objective_metric_strategy.calculate_metric(self.val_data[1], y_proba)

        # Pegando a profundidade ideal e salvando nos parâmetros
        best_iteration = model.best_iteration
        trial.set_user_attr("n_estimators", best_iteration)
        trial.report(score, best_iteration)

        return score
    
    
    def tune_hyperparams(self) -> None:
        """
        Método para realizar a tunagem dos hiperparâmetros do modelo.
        """
        print("="*100)
        print("Tunando hiperparâmetros...")

        # Contando o número de registros de cada classe
        counts_classes = np.bincount(self.train_data[1])
        negatives = counts_classes[0]
        positives = counts_classes[1]

        # Definindo o peso base para as classes positivas como sendo a razão entre o número de registros negativos e positivos
        weight_class_1 = negatives / positives
        
        # Estudo para otimizar os hiperparâmetros
        study = optuna.create_study(
            direction = self.optuna_direction,
            pruner = MedianPruner(
                n_startup_trials = 5,
                n_warmup_steps = 30
            )
        )

        # Otimizando os hiperparâmetros
        study.optimize(
            lambda trial: self.objective(trial, weight_class_1),
            n_trials = self.n_trials_optuna,
            show_progress_bar = True
        )

        # Salvando os melhores hiperparâmetros
        self.best_hyperparams = study.best_params

        # Salvando a profundidade ideal
        best_iteration = study.best_trial.user_attrs["n_estimators"]
        self.best_hyperparams["n_estimators"] = best_iteration

        print(f"Melhor Score: {study.best_value:.4f}")
        print("Melhores Hiperparâmetros:")
        print("="*50)
        for key, value in self.best_hyperparams.items():
            print(f"  {key}: {value}")

        print("Tunagem concluída.")


    def save_best_hyperparams(self) -> None:
        """
        Método para salvar os hiperparâmetros externamente.
        """
        # Se tiver um diretório de output...
        if self.output_dir:
            # Converte os tipos
            params_to_save = {
                k: (int(v) if isinstance(v, np.integer) else
                    float(v) if isinstance(v, np.floating) else v)
                for k, v in self.best_hyperparams.items()
            }
            # Cria o caminho do arquivo
            hyperparams_save_path = os.path.join(self.output_dir, "best_hyperparams.json")

            try:
                # Salva os parâmetros no arquivo JSON
                with open(hyperparams_save_path, "w") as f:
                    json.dump(params_to_save, f, indent = 4)
                print("-> Hiperparâmetros salvos em:", hyperparams_save_path)
            except Exception as e:
                print("-> Erro ao salvar hiperparâmetros:", e)


    def optimize_threshold(self) -> None:
        """
        Treina um modelo temporário apenas no conjunto de treino para definir um limiar de forma justa no conjunto de validação.
        """
        # Se não tiver estratégia de otimização de limiar, ignora
        if not self.threshold_optimization_strategy:
            return
        
        print("="*100)
        
        # Configura o modelo com os melhores hiperparâmetros
        temp_params = self.best_hyperparams.copy()

        # Cria o modelo
        temp_model = xgb.XGBClassifier(
            objective = "binary:logistic",
            eval_metric = self.xgboost_early_stopping,
            random_state = 42,
            **temp_params
        )

        # Treina apenas no treino
        temp_model.fit(self.train_data[0], self.train_data[1])

        # Roda a estratégia de otimização do limiar
        self.eval_threshold = self.threshold_optimization_strategy.run(
            temp_model,
            self.val_data[0],
            self.val_data[1]
        )

        print(f"Limiar definido: {self.eval_threshold:.4f}")


    def fit_best_model(self) -> None:
        """
        Método para ajustar o modelo com os melhores hiperparâmetros no conjunto de (treino + validação).
        """
        print("="*100)
        print("Iniciando treinamento do modelo final...")

        # Criando o modelo
        best_model = xgb.XGBClassifier(
            objective = "binary:logistic",
            eval_metric = self.xgboost_early_stopping,
            random_state = 42,
            **self.best_hyperparams
        )

        # Ajustando no conjunto de (treino + validação)
        best_model.fit(self.train_and_val_data[0],
                       self.train_and_val_data[1])

        # Salvando o modelo internamente
        self.best_model = best_model

        # Salvando o modelo final
        if self.output_dir:
            model_save_path = os.path.join(self.output_dir, "best_model.json")
            try:
                self.best_model.get_booster().save_model(model_save_path)
                print("Modelo salvo em:", model_save_path)
            except Exception as e:
                print("Erro ao salvar modelo:", e)

        print("Treinamento final concluído.")


    def calculate_stats_results(self, y_true: np.array, y_proba: np.array, y_proba_true: np.array, y_pred: np.array, dataset_name: str) -> None:
        """
        Método para calcular e exibir as estatísticas do resultado.

        Args:
            y_true (np.array): Array com os rótulos verdadeiros.
            y_proba (np.array): Array com as probabilidades preditas para as duas classes.
            y_proba_true (np.array): Array com as probabilidades preditas apenas para a classe positiva.
            y_pred (np.array): Array com os rótulos preditos (0 ou 1).
            dataset_name (str): Nome do dataset sendo avaliado ('val' ou 'test').
        """
        # Calculando as métricas
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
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

        # Se for o conjunto de teste, salva os resultados internamente
        if dataset_name == "test":
            self.model_results = model_results

        # Salvando os resultados externamente
        if self.output_dir:
            results_save_path = os.path.join(self.output_dir, f"model_results_{dataset_name}.json")
            try:
                with open(results_save_path, "w") as f:
                    json.dump(model_results, f, indent = 4)
                print("-> Resultados do modelo salvos em:", results_save_path)
            except Exception as e:
                print("-> Erro ao salvar resultados:", e)


    def plot_confusion_matrix(self, y_pred: np.array) -> None:
        """
        Método para calcular e plotar a matriz de confusão.

        Args:
            y_pred (np.array): Array com os rótulos preditos (0 ou 1).
        """
        # Calculando a matriz de confusão
        cm = confusion_matrix(self.test_data[1], y_pred)

        # Criando o plot da matriz
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, 
                                      display_labels=["0", "1"])

        fig, ax = plt.subplots(figsize=(3, 3))
        
        # Plotando a matriz de confusão
        disp.plot(cmap=plt.cm.Blues, 
                xticks_rotation='horizontal',
                ax=ax,
                colorbar=False)

        ax.set_title("Matriz de confusão")

        # Salvando a matriz
        if self.output_dir:
            matrix_save_path = os.path.join(self.output_dir, "confusion_matrix.png")
            try:
                fig.savefig(matrix_save_path, bbox_inches = "tight")
                print("-> Matriz de confusão salva em", matrix_save_path)
            except Exception as e:
                print("-> Erro ao salvar a matriz de confusão:", e)
        
        plt.show()
        plt.close(fig)


    def plot_probabilities_distributions(self, y_proba_true: np.array) -> None:
        """
        Método para plotar as distribuições das probabilidades preditas para cada classe.

        Args:
            y_proba_true (np.array): Array com as probabilidades preditas apenas para a classe positiva.
        """
        # Separando as probabilidades por classe real
        proba_class_0 = y_proba_true[self.test_data[1] == 0]
        proba_class_1 = y_proba_true[self.test_data[1] == 1]

        # Limites dos compartimentos
        bins = np.linspace(0, 1, 30)

        fig = plt.figure(figsize=(8, 5))

        # Plot da classe 0 (aprovados)
        plt.hist(
            proba_class_0,
            bins = bins,
            color = "#0084B5",
            alpha = 0.8,
            label = "Classe 0",
            density = True
        )

        # Plot da classe 1 (reprovados)
        plt.hist(
            proba_class_1,
            bins = bins,
            color = "#D03642",
            alpha = 0.8,
            label = "Classe 1",
            density = True
        )

        # Label adaptativo para a linha do limiar
        if self.threshold_optimization_strategy:
            threshold_label = f"Limiar otimizado ({self.eval_threshold:.2f})"
        else:
            threshold_label = f"Limiar padrão ({self.eval_threshold:.2f})"

        # Linha vertical no limiar
        plt.axvline(
            x = self.eval_threshold,
            color = "black",
            linestyle = "--",
            linewidth = 2,
            label = threshold_label
        )

        plt.title('Distribuição de probabilidades por classe')
        plt.xlabel('Probabilidade prevista (P[y=1])')
        plt.ylabel('Densidade')
        # plt.ylim((0, 16))
        plt.legend()
        plt.grid(axis='y', alpha=0.5)

        # Salvando o gráfico
        if self.output_dir:
            distributions_save_path = os.path.join(self.output_dir, "probability_distribution.png")
            try:
                fig.savefig(distributions_save_path, bbox_inches = "tight")
                print("-> Distribuição de probabilidade salva em", distributions_save_path)
            except Exception as e:
                print("-> Erro ao salvar gráfico de distribuição de probabilidades:", e)

        plt.show()
        plt.close(fig)


    def eval_best_model(self) -> None:
        """
        Método para avaliar o melhor modelo ajustado, calculando suas estatísticas e as distribuições de probabilidade.
        """
        print("="*100)

        # Calculando as predições para o conjunto de validação
        y_proba_val = self.best_model.predict_proba(self.val_data[0])
        y_proba_val_true = np.array([y[1] for y in y_proba_val])

        y_pred_val = np.zeros(self.val_data[1].size)
        y_pred_val[y_proba_val_true >= self.eval_threshold] = 1

        # Calculando as predições para o conjunto de teste
        y_proba_test = self.best_model.predict_proba(self.test_data[0])
        y_proba_test_true = np.array([y[1] for y in y_proba_test])

        y_pred_test = np.zeros(self.test_data[1].size)
        y_pred_test[y_proba_test_true >= self.eval_threshold] = 1

        # Calculando as estatísticas de validação e de teste
        print("="*100)
        self.calculate_stats_results(self.val_data[1], y_proba_val, y_proba_val_true, y_pred_val, "val")
        self.calculate_stats_results(self.test_data[1], y_proba_test, y_proba_test_true, y_pred_test, "test")
        print("="*100)

        # Calculando e plotando a matriz de confusão
        self.plot_confusion_matrix(y_pred_test)
        # Calculando e plotando as distribuições de probabilidade preditas
        self.plot_probabilities_distributions(y_proba_test_true)


    def plot_scatter_shap(self) -> None:
        """
        Método para plotar e salvar o gráfico de pontos dos valores SHAP.
        """
        # Plotando o gráfico scatter dos valores SHAP
        shap.summary_plot(self.shap_results, show = False, max_display = self.max_display_shap)

        # Salvando o gráfico
        if self.output_dir:
            scatter_save_path = os.path.join(self.output_dir, "shap_scatter_plot.png")
            try:
                plt.savefig(scatter_save_path, bbox_inches = "tight")
                print("-> Gráfico de pontos SHAP salvo em", scatter_save_path)
            except Exception as e:
                print("-> Erro ao salvar gráfico de pontos SHAP:", e)

        plt.clf()


    def plot_bar_shap(self) -> None:
        """
        Método para plotar e salvar o gráfico de barras dos valores SHAP.
        """
        # Plotando o gráfico de barras dos valores SHAP
        shap.summary_plot(self.shap_results, plot_type = "bar", show = False, max_display = self.max_display_shap)

        # Ajustando o rótulo do eixo x
        plt.xlabel("Valor SHAP absoluto médio")

        # Salvando o gráfico
        if self.output_dir:
            bars_save_path = os.path.join(self.output_dir, "shap_bar_plot.png")
            try:
                plt.savefig(bars_save_path, bbox_inches = "tight")
                print("-> Gráfico de barras SHAP salvo em", bars_save_path)
            except Exception as e:
                print("-> Erro ao salvar gráfico de barras SHAP:", e)

        plt.clf()


    def analyze_shap_consistency(self) -> pd.DataFrame:
        """
        Analisa a consistência (monotonicidade) e o impacto (high vs low) dos valores SHAP.

        Returns:
            pd.DataFrame: DataFrame com as estatísticas da análise de consistência.
        """
        print("="*100)
        print("Analisando consistência dos valores SHAP...")

        # Extraindo e tratando os dados do SHAP
        shap_vals = self.shap_results.values

        if len(shap_vals.shape) == 3:
            shap_vals = shap_vals[:, :, 1]

        data_vals = self.shap_results.data
        feature_names = self.shap_results.feature_names

        results = []

        min_support = max(30, int(len(data_vals) * 0.01))

        # Para cada feature...
        for i, feature in enumerate(feature_names):
            # Vetores brutos
            x = data_vals[:, i]
            phi = shap_vals[:, i] # Valores SHAP

            # Trata NaNs e converte para float para garantir cálculos numéricos
            try:
                x = np.array(x, dtype = float)
                mask = ~np.isnan(x)
                x_clean = x[mask]
                phi_clean = phi[mask]
            except (ValueError, TypeError):
                continue

            n_valid = len(x_clean)

            # Se a feature tiver muito poucos dados, registramos o SHAP, mas zeramos as estatísticas
            if n_valid < min_support:
                results.append({
                    "Feature": feature,
                    "Consistency": 0.0,
                    "Impact gap": 0.0,
                    "Interaction ratio": 0.0,
                    "Mean |SHAP|": np.mean(np.abs(phi_clean)) if n_valid > 0 else 0.0,
                    "Support": f"{(n_valid / len(data_vals)) * 100:.2f}%"
                })
                continue

            ##### Correlação de Spearman (consistência da direção) #####
            # +1: Sempre que X sobe, SHAP sobe; -1: Sempre que X sobe, SHAP desce
            corr, p_value = spearmanr(x_clean, phi_clean)

            # Se a correlação for NaN ou não for estatisticamente significativa, zeramos
            if np.isnan(corr) or p_value > 0.05:
                corr = 0.0

            ##### Análise de Gap (impacto alto valor vs baixo valor) #####

            # Define limiares (percentis 25 e 75)
            p25 = np.percentile(x_clean, 25)
            p75 = np.percentile(x_clean, 75)

            mask_low = x_clean <= p25
            mask_high = x_clean >= p75

            gap = 0.0

            # Calcula o impacto de gap como sendo a diferença entre as médias
            # dos SHAPs dos dois conjuntos (alvo valor e baixo valor da feature)
            if np.any(mask_low) and np.any(mask_high):
                mean_shap_low = np.mean(phi_clean[mask_low])
                mean_shap_high = np.mean(phi_clean[mask_high])
                gap = mean_shap_high - mean_shap_low

            ##### Análise de ruído/interação (o quanto foge de uma linha simples) #####
            # Se o ruído for alto, o gráfico de dependência é uma "nuvem" (interações fortes)
            # Se for baixo, é uma linha definida (relação direta)

            noise = 0.0

            # Se tiver variação (para a regressão)...
            if len(np.unique(x_clean)) > 1:
                # Faz um ajuste linear simples apenas para pegar o resíduo
                # Cria um polinômio com o ajuste
                coeffs = np.polyfit(x_clean, phi_clean, 1)
                # Avalia esse polinômio nos valores da feature
                trend_line = np.polyval(coeffs, x_clean)
                # Calcula os resíduos
                residuals = phi_clean - trend_line
                # O ruído é o desvio padrão dos resíduos
                noise = np.std(residuals)

            # Amplitude total do impacto da feature
            shap_range = np.max(phi_clean) - np.min(phi_clean)

            # Calcula a razão do ruído em relação à amplitude dos valores SHAP
            if shap_range > 1e-5:
                interaction_ratio = noise / shap_range
            else:
                interaction_ratio = 0.0

            results.append({
                "Feature": feature,
                "Consistency": corr,
                "Impact gap": gap,
                "Interaction ratio": interaction_ratio,
                # Importância global padrão
                "Mean |SHAP|": np.mean(np.abs(phi_clean)),
                "Support": f"{(n_valid / len(data_vals)) * 100:.2f}%"
            })

        # Formatando o resultado
        df = pd.DataFrame(results)

        # Ordenando pelas features mais importantes (com maior SHAP absoluto médio)
        if not df.empty:
            df = df.sort_values("Mean |SHAP|", ascending = False)

            # Arredondando para ficar melhor na imagem
            df_display = df.round(4)

            # Lógica de salvamento como imagem e CSV
            if self.output_dir:
                ### Salvando como CSV ###
                csv_path = os.path.join(self.output_dir, "shap_consistency_analysis.csv")
                df.to_csv(csv_path, index = False)
                print(f"-> Tabela de análise SHAP salva como CSV em: {csv_path}")

                ### Salvando como imagem ###

                # Definindo larguras relativas para as colunas
                n_cols = len(df_display.columns)
                width_feature = 0.25
                width_others = (1.0 - width_feature) / (n_cols - 1)
                # Criando a lista de larguras
                widths = [width_feature] + [width_others] * (n_cols - 1)

                # Criando a figura
                fig_height = 2 + (len(df_display) * 0.3)
                fig, ax = plt.subplots(figsize = (14, fig_height))

                # Removendo os eixos
                ax.axis("off")
                ax.axis("tight")

                # Criando a tabela
                table = ax.table(cellText = df_display.values,
                                 colLabels = df_display.columns,
                                 colWidths = widths,
                                 loc = "center",
                                 cellLoc = "center")
                
                # Estilização da tabela
                table.auto_set_font_size(False)
                table.set_fontsize(10)
                # Escala horizontal e vertical das células
                table.scale(1.0, 1.5)

                # Encontrando os índices das colunas de correlação e impact gap para verificação
                try:
                    idx_consistency = df_display.columns.get_loc("Consistency")
                    idx_gap = df_display.columns.get_loc("Impact gap")
                    idx_ratio = df_display.columns.get_loc("Interaction ratio")
                    idx_importance = df_display.columns.get_loc("Mean |SHAP|")
                except KeyError:
                    idx_consistency = 1
                    idx_gap = 2
                    idx_ratio = 3
                    idx_importance = 4

                # Iterando sobre as células para estilizar
                for (row, col), cell in table.get_celld().items():
                    # Cabeçalho
                    if row == 0:
                        cell.set_text_props(weight = "bold")
                        cell.set_facecolor("#e6e6e6")
                    # Linhas de dados
                    else:
                        # Pegando os valores dessa linha
                        val_consistency = df_display.iloc[row - 1, idx_consistency]
                        val_gap = df_display.iloc[row - 1, idx_gap]
                        val_ratio = df_display.iloc[row - 1, idx_ratio]
                        val_importance = df_display.iloc[row - 1, idx_importance]

                        # Limiares de relevância
                        is_consistent = abs(val_consistency) >= 0.01
                        is_impactful = abs(val_gap) >= 0.01
                        has_high_interaction = val_ratio > 0.2
                        is_relevant = val_importance >= 0.005

                        # Features consistentes e com muita interação
                        if is_consistent and is_impactful and is_relevant and has_high_interaction:
                            cell.set_facecolor("#cce5ff")
                        # Consistente e com pouca interação
                        elif is_consistent and is_impactful and is_relevant and not has_high_interaction:
                            cell.set_facecolor("#d4edda")
                        # Inconsistente mas com muita interação
                        elif (not is_consistent) and is_relevant and has_high_interaction:
                            cell.set_facecolor("#fff3cd")
                        else:
                            cell.set_facecolor("white")

                plt.title(f"Análise da consistência SHAP", pad = 20)

                img_save_path = os.path.join(self.output_dir, "shap_consistency_table.png")

                try:
                    plt.savefig(img_save_path, bbox_inches = "tight", dpi = 300)
                    print(f"-> Tabela de análise SHAP salva como imagem em: {img_save_path}")
                except Exception as e:
                    print(f"-> Erro ao salvar imagem da tabela SHAP: {e}")

                plt.close(fig)

        print("Análise de consistência concluída.")

        return df


    def plot_complex_interactions(self, df_consistency: pd.DataFrame) -> None:
        """
        Gera dependence plots focados em interação para as variáveis com alta interaction ratio.

        Args:
            df_consistency (pd.DataFrame): DataFrame das análises de consistência.
        """
        print("="*100)
        print("Gerando gráficos de dependência para interações complexas...")

        # Filtrando features que possuem interação e que são relevantes
        complex_features = df_consistency[
            (df_consistency["Interaction ratio"] > 0.20) &
            (df_consistency["Mean |SHAP|"] > 0.005)
        ]

        features_to_plot = complex_features["Feature"].tolist()

        if not features_to_plot:
            print("Nenhuma feature com interação complexa relevante encontrada.")
            return
        
        # Criando uma pasta específica
        if self.output_dir:
            interaction_dir = os.path.join(self.output_dir, "interaction_plots")
            os.makedirs(interaction_dir, exist_ok = True)

        # Para cada feature que terá o gráfico plotado...
        for feature in features_to_plot:
            try:
                # Cria uma figura nova para garantir limpeza
                fig, ax = plt.subplots(figsize = (10, 6))

                # Plotando o gráfico
                shap.dependence_plot(
                    feature,
                    self.shap_results.values,
                    self.shap_results.data,
                    feature_names = self.shap_results.feature_names,
                    interaction_index = "auto",
                    alpha = 0.5,
                    show = False,
                    ax = ax,
                )

                plt.title(f"Dependência: {feature} (colorido por interação automática)", pad = 20)
                plt.tight_layout()

                if self.output_dir:
                    safe_name = feature.replace("/", "_").replace(" ", "_")
                    save_path = os.path.join(interaction_dir, f"dep_{safe_name}.png")
                    plt.savefig(save_path, bbox_inches = "tight", dpi = 150)
                    print(f"-> Salvo: {save_path}")

                plt.close(fig)

            except Exception as e:
                print(f"Erro ao plotar {feature}: {e}")
                plt.close()

        print("Gráficos de interação gerados.")
        print("="*100)


    def save_shap_values(self, eval_subset: pd.DataFrame) -> None:
        """
        Método para salvar os valores SHAP calculados externamente.

        Args:
            eval_subset (pd.DataFrame): Subconjunto de teste sobre o qual os valores SHAP foram calculados.
        """
        if self.output_dir:
            try:
                # Salvando o objeto completo como pickle
                pkl_path = os.path.join(self.output_dir, "shap_explanation.pkl")
                with open(pkl_path, "wb") as f:
                    pickle.dump(self.shap_results, f)
                print(f"-> Objeto SHAP Explanation salvo em: {pkl_path}")

                # Salvando em CSV
                df_shap_values = pd.DataFrame(
                    self.shap_results.values,
                    columns = self.shap_results.feature_names,
                    index = eval_subset.index
                )

                csv_path = os.path.join(self.output_dir, "shap_values_raw.csv")
                df_shap_values.to_csv(csv_path)
                print(f"-> Valores SHAP salvos como CSV em: {csv_path}")

            except Exception as e:
                print(f"-> Erro ao salvar SHAP (pickle/CSV): {e}")


    def apply_shap(self) -> None:
        """
        Método para calcular os valores SHAP no conjunto de teste e plotar os gráficos.
        """
        print("="*100)
        print("Calculando valores SHAP...")

        # Criando amostra do background
        # Tamanho máximo do background (para não estourar)
        limit_background = self.shap_background_size if self.shap_background_size else 1000
        # Se o conjunto for maior que o limite, amostra mantendo a proporção entre as classes
        if len(self.train_and_val_data[0]) > limit_background:
            _, background, _, _ = train_test_split(
                self.train_and_val_data[0],
                self.train_and_val_data[1],
                test_size = limit_background,
                stratify = self.train_and_val_data[1],
                random_state = 42
            )
        # Se for menor, usa o dataset inteiro
        else:
            background = self.train_and_val_data[0]

        print(f"- Background size global: {len(background)}")
        background_float = background.astype(float)

        # Criando o explainer
        explainer = shap.TreeExplainer(
            self.best_model,
            data = background_float,
            feature_perturbation = "interventional",
            model_output = "probability"
        )

        self.explainer = explainer

        # Definindo quais conjuntos serão processados
        if self.shap_eval_set == "both":
            eval_sets_to_run = ["train_val", "test"]
        elif self.shap_eval_set in ["test", "train_val"]:
            eval_sets_to_run = [self.shap_eval_set]
        else:
            raise ValueError("O parâmetro shap_eval_set deve ser 'test', 'train_val' ou 'both'.")
        
        original_output_dir = getattr(self, "output_dir", None)

        for current_eval_set in eval_sets_to_run:
            print(f"\n--- Iniciando análise SHAP para o conjunto: {current_eval_set.upper()} ---")

            # Atualizando o diretório de saída temporariamente para as subpastas
            if original_output_dir:
                self.output_dir = os.path.join(original_output_dir, f"shap_{current_eval_set}")
                os.makedirs(self.output_dir, exist_ok = True)

            # Selecionando a base de dados alvo
            if current_eval_set == "test":
                data_to_eval_X = self.test_data[0]
                data_to_eval_y = self.test_data[1]
            else:
                data_to_eval_X = self.train_and_val_data[0]
                data_to_eval_y = self.train_and_val_data[1]

            # Definindo o subset de avaliação
            # Se tiver passado um tamanho específico de conjunto de avaliação e ele for menor que o conjunto inteiro,
            # seleciona aleatoriamente do conjunto
            if current_eval_set == "train_val":
                shap_eval_size = self.shap_train_val_eval_size
            else:
                shap_eval_size = self.shap_test_eval_size

            if shap_eval_size and shap_eval_size < len(data_to_eval_X):
                _, eval_subset, _, _ = train_test_split(
                    data_to_eval_X,
                    data_to_eval_y,
                    test_size = shap_eval_size,
                    stratify = data_to_eval_y,
                    random_state = 42
                )
            # Se não, usa o conjunto inteiro de teste
            else:
                eval_subset = data_to_eval_X

            print(f"- Evaluation size ({current_eval_set}): {len(eval_subset)}")
            eval_subset_float = eval_subset.astype(float)

            # Calculando os valores SHAP
            shap_values = explainer(eval_subset_float)

            # Garantindo que o objeto tenha apenas a dimensão da classe positiva
            if len(shap_values.values.shape) == 3:
                shap_values = shap.Explanation(
                    values = shap_values.values[:, :, 1],
                    base_values = shap_values.base_values[:, 1] if len(shap_values.base_values.shape) > 1 else shap_values.base_values,
                    data = shap_values.data,
                    feature_names = shap_values.feature_names
                )

            # Salvando os resultados
            self.shap_results = shap_values

            # Se não foi indicada nenhuma quantidade de features a ser plotada, mostra todas
            if self.max_display_shap is None:
                self.max_display_shap = self.X.shape[1]

            # Plotando os gráficos
            self.plot_scatter_shap()
            self.plot_bar_shap()

            # Análise de consistência
            df_analysis = self.analyze_shap_consistency()
            self.plot_complex_interactions(df_analysis)

            # Salvando os valores SHAP
            self.save_shap_values(eval_subset)

        if original_output_dir:
            self.output_dir = original_output_dir

        print("\nCálculo dos valores SHAP concluído para os conjuntos solicitados.")
        print("="*100)