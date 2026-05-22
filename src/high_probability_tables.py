import pandas as pd 
import numpy as np


def calculate_deciles(y_pred: np.array, y_true: np.array) -> pd.DataFrame:
    """
    Separa as predições em decis.

    Args:
        y_pred (np.array): Array com as probabilidades preditas.
        y_true (np.array): Array com os rótulos verdadeiros.

    Returns:
        pd.DataFrame: DataFrame com a coluna `decile` indicando o decil de cada registro.
    """

    # Agrupando os valores em um DataFrame
    df = pd.DataFrame({
        "y_pred": y_pred,
        "y_true": y_true
    })

    # Ordenando pela probabilidade predita
    df = df.sort_values(by = "y_pred", ascending = False).reset_index(drop = True)

    # Criando os decis
    df["decile"] = pd.qcut(df["y_pred"], q = 10, labels = False, duplicates = "drop") + 1

    return df


def calculate_proportions_in_greater_decile(deciles: pd.DataFrame, y_true: np.array, group_size: int = 1000) -> pd.DataFrame:
    """
    Calcula as proporções de reprovados no último decil das predições por grupo de separação.

    Args:
        deciles (pd.DataFrame): DataFrame com a informação de decil de cada registro retornado pela função `calculate_deciles`.
        y_true (np.array): Array com os rótulos verdadeiros dos registros.
        group_size (int): Tamanho dos grupos.

    Returns:
        pd.DataFrame: DataFrame com os resultados.
    """

    # Pegando os registros do primeiro decil
    df_decil1 = deciles[deciles["decile"] == 10].copy()
    # Separando em grupos
    df_decil1["group"] = np.ceil((df_decil1.index + 1)/group_size).astype(int)

    # Calculando as métricas por grupo
    df_analysis = df_decil1.groupby("group").agg(
        total_records = ("group", "size"),
        num_true = ("y_true", "sum")
    ).reset_index()

    # Calculando os valores acumulados
    df_analysis["total_records_accum"] = df_analysis["total_records"].cumsum()
    df_analysis["num_true_accum"] = df_analysis["num_true"].cumsum()

    # Calculando a proporção dos verdadeiros em cada grupo
    df_analysis["prop_true"] = df_analysis["num_true_accum"] / df_analysis["total_records_accum"]

    # Calculando a proporção acumulada do total de verdadeiros
    total_true = np.sum(y_true)
    df_analysis["prop_accum_total"] = df_analysis["num_true_accum"] / total_true

    # Filtrando e renomeando as colunas
    df_analysis = df_analysis[["total_records_accum", "num_true_accum", "prop_true", "prop_accum_total"]]

    df_analysis.rename(columns = {
        "total_records_accum": "N° de alunos (maiores probabilidades)",
        "num_true_accum": "N° de reprovados",
        "prop_true": "Proporção de reprovados",
        "prop_accum_total": "Proporção de reprovados do total"
    }, inplace = True)

    return df_analysis


def calculate_proportions_in_n_greater_probabilities(y_pred: np.array,
                                                     y_true: np.array,
                                                     n: int = 15000,
                                                     group_size: int = 1000) -> pd.DataFrame:
    """
    Calcula as proporções de reprovados nos `n` registros com maiores probabilidades preditas por grupo de separação.

    Args:
        y_pred (np.array): Array com as probabilidades preditas.
        y_true (np.array): Array com os rótulos verdadeiros.
        n (int): Número de registros a serem considerados.
        group_size (int): Tamanho dos grupos.

    Returns:
        pd.DataFrame: DataFrame com os resultados.
    """

    # Agrupando os valores em um DataFrame
    df = pd.DataFrame({
        "y_pred": y_pred,
        "y_true": y_true
    })

    # Ordenando pela probabilidade predita
    df = df.sort_values(by = "y_pred", ascending = False).reset_index(drop = True)

    # Filtrando para as n maiores probabilidades
    df = df.iloc[:n].copy()

    # Separando em grupos
    df["group"] = np.ceil((df.index + 1)/group_size).astype(int)

    # Calculando as métricas por grupo
    df_analysis = df.groupby("group").agg(
        total_records = ("group", "size"),
        num_true = ("y_true", "sum")
    ).reset_index()

    # Calculando os valores acumulados
    df_analysis["total_records_accum"] = df_analysis["total_records"].cumsum()
    df_analysis["num_true_accum"] = df_analysis["num_true"].cumsum()

    # Calculando a proporção dos verdadeiros em cada grupo
    df_analysis["prop_true"] = df_analysis["num_true_accum"] / df_analysis["total_records_accum"]

    # Calculando a proporção acumulada do total de verdadeiros
    total_true = np.sum(y_true)
    df_analysis["prop_accum_total"] = df_analysis["num_true_accum"] / total_true

    # Filtrando e renomeando as colunas
    df_analysis = df_analysis[["total_records_accum", "num_true_accum", "prop_true", "prop_accum_total"]]

    df_analysis.rename(columns = {
        "total_records_accum": "N° de alunos (maiores probabilidades)",
        "num_true_accum": "N° de reprovados",
        "prop_true": "Proporção de reprovados",
        "prop_accum_total": "Proporção de reprovados do total"
    }, inplace = True)

    df_analysis["Proporção de reprovados"] = df_analysis["Proporção de reprovados"].apply(lambda x: f"{x:.2f}")
    df_analysis["Proporção de reprovados do total"] = df_analysis["Proporção de reprovados do total"].apply(lambda x: f"{x:.2f}")

    return df_analysis