"""
Análises complementares de relato e triagem (sem retreinamento de modelos).

Calcula, a partir dos arquivos já salvos no projeto:
1. Taxa de alerta do limiar F1 e métricas operacionais (PPV, NPV, Recall, Lift)
   em taxas fixas de alerta (Top 10%, 20% e 30%) sobre o conjunto consolidado de 2025.
2. Tamanhos amostrais, prevalência, PR-AUC e PR-AUC normalizada (PR-AUC / prevalência)
   por estação climática de teste de 2025.
3. Hiperparâmetros ótimos das quatro janelas (modelos completo e reduzido final)
   e verificação de fronteiras do espaço de busca.
4. Direção média dos efeitos SHAP (correlação de Spearman e gap alto vs. baixo)
   a partir dos arquivos shap_consistency_analysis.csv já salvos.
5. Versões do ambiente Python e bibliotecas utilizadas (reprodutibilidade).
"""

import glob
import json
import os
import platform
import re
import sys

import numpy as np
import optuna
import pandas as pd
import shap
import sklearn
import xgboost as xgb


ESTACOES = ["Verão", "Outono", "Inverno", "Primavera"]


def encontrar_pasta_filtrada_final(estacao: str) -> str:
    padrao = f"ajustes_modelos/2025_{estacao.lower()}_filtrando_colunas_*"
    candidatos = [p for p in glob.glob(padrao) if os.path.isdir(p)]
    return max(
        candidatos,
        key=lambda p: int(re.search(r"_(\d+)$", p).group(1))
        if re.search(r"_(\d+)$", p)
        else -1,
    )


def metricas_taxa_fixa(y_true: np.ndarray, y_prob: np.ndarray, fracoes=(0.10, 0.20, 0.30)) -> pd.DataFrame:
    n = len(y_true)
    prevalencia = y_true.mean()
    ordem = np.argsort(-y_prob, kind="mergesort")
    y_ord = y_true[ordem]
    p_ord = y_prob[ordem]

    linhas = []
    for frac in fracoes:
        k = int(round(n * frac))
        top_y = y_ord[:k]
        rest_y = y_ord[k:]
        tp = top_y.sum()
        fp = k - tp
        fn = rest_y.sum()
        tn = (n - k) - fn

        ppv = tp / k
        npv = tn / (n - k)
        recall = tp / (tp + fn)
        especificidade = tn / (tn + fp)
        lift = ppv / prevalencia
        limiar = p_ord[k - 1]

        linhas.append(
            {
                "Top_%": f"Top {int(frac * 100)}%",
                "N_alertas": k,
                "Limiar_score": limiar,
                "PPV": ppv,
                "NPV": npv,
                "Recall": recall,
                "Especificidade": especificidade,
                "Lift": lift,
            }
        )
    return pd.DataFrame(linhas)


def main() -> None:
    print("=" * 90)
    print("1. PREVALÊNCIA, TAMANHOS AMOSTRAIS, TAXA DE ALERTA (F1) E PR-AUC NORMALIZADA (2025)")
    print("=" * 90)
    df_probs = pd.read_csv("resultados/resultados_probabilidades_2025.csv")
    prev_global = df_probs["TARGET_REAL"].mean()
    print(f"Consolidado 2025: N = {len(df_probs):,} | Prevalência = {prev_global:.4f} ({prev_global:.2%})\n")

    linhas_est = []
    for est in ESTACOES:
        sub = df_probs[df_probs["ESTACAO_TESTE"] == f"{est}/2025"]
        n_test = len(sub)
        prev = sub["TARGET_REAL"].mean()
        res_path = f"ajustes_modelos/2025_{est.lower()}_todas_colunas/model_results_test.json"
        res = json.load(open(res_path, encoding="utf-8"))
        # Taxa de alerta implícita pela matriz de confusão: P(y_hat=1) = prev * recall / precision
        alert_rate = prev * res["recall"] / res["precisao"]
        linhas_est.append(
            {
                "Estacao": est,
                "N_teste": n_test,
                "Prevalencia": prev,
                "AUC_ROC": res["auc_score"],
                "PR_AUC": res["ap"],
                "PR_AUC_norm_lift": res["ap"] / prev,
                "Alert_Rate_F1": alert_rate,
                "Recall_F1": res["recall"],
                "Precisao_F1": res["precisao"],
            }
        )
    df_est = pd.DataFrame(linhas_est)
    print(df_est.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 90)
    print("2. MÉTRICAS OPERACIONAIS EM TAXAS FIXAS DE ALERTA (CONSOLIDADO 2025)")
    print("=" * 90)
    df_top = metricas_taxa_fixa(
        df_probs["TARGET_REAL"].to_numpy(),
        df_probs["PROB_PREDITA"].to_numpy(),
        fracoes=(0.10, 0.20, 0.30),
    )
    print(df_top.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 90)
    print("3. MELHORES HIPERPARÂMETROS (XGBOOST COMPLETO E REDUZIDO FINAL)")
    print("=" * 90)
    print("--- Modelo Completo (62 colunas, 50 trials) ---")
    hp_comp = []
    for est in ESTACOES:
        hp = json.load(open(f"ajustes_modelos/2025_{est.lower()}_todas_colunas/best_hyperparams.json", encoding="utf-8"))
        hp["Estacao"] = est
        hp_comp.append(hp)
    cols_hp = ["Estacao", "learning_rate", "max_depth", "gamma", "min_child_weight", "subsample", "colsample_bytree", "scale_pos_weight", "n_estimators"]
    print(pd.DataFrame(hp_comp)[cols_hp].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- Modelo Reduzido Final (17-19 colunas, 100 trials) ---")
    hp_red = []
    for est in ESTACOES:
        pasta = encontrar_pasta_filtrada_final(est)
        hp = json.load(open(os.path.join(pasta, "best_hyperparams.json"), encoding="utf-8"))
        hp["Estacao"] = est
        hp["Pasta"] = os.path.basename(pasta)
        hp_red.append(hp)
    print(pd.DataFrame(hp_red)[["Estacao", "Pasta"] + cols_hp[1:]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 90)
    print("4. DIREÇÃO DOS EFEITOS SHAP (MODELOS COMPLETOS, RETREINO 2025)")
    print("=" * 90)
    dfs_cons = []
    for est in ESTACOES:
        p = f"ajustes_modelos/2025_{est.lower()}_todas_colunas/shap_train_val/shap_consistency_analysis.csv"
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["Estacao"] = est
            dfs_cons.append(d)
    if dfs_cons:
        df_cons = pd.concat(dfs_cons, ignore_index=True)
        resumo_shap = (
            df_cons.groupby("Feature")[["Mean |SHAP|", "Consistency", "Impact gap"]]
            .mean()
            .sort_values("Mean |SHAP|", ascending=False)
            .head(20)
        )
        print(resumo_shap.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 90)
    print("5. CONTAGEM DE CAMPOS ORIGINAIS NOS MODELOS REDUZIDOS")
    print("=" * 90)
    for est in ESTACOES:
        pasta = encontrar_pasta_filtrada_final(est)
        m = json.load(open(os.path.join(pasta, "best_model.json"), encoding="utf-8"))
        feats = m["learner"]["feature_names"]
        raw_fields = set()
        for f in feats:
            if f.startswith("REGIAO_"):
                raw_fields.add("REGIAO")
            elif f.startswith("CS_RACA_"):
                raw_fields.add("CS_RACA")
            elif f.startswith("CS_ZONA_"):
                raw_fields.add("CS_ZONA")
            elif f.startswith("ESTACAO_ANO_"):
                raw_fields.add("ESTACAO_ANO")
            else:
                raw_fields.add(f)
        print(f"{est:10s}: {len(feats)} colunas -> {len(raw_fields)} campos originais | dummies: {[f for f in feats if f.startswith(('REGIAO_','CS_RACA_','CS_ZONA_','ESTACAO_ANO_'))]}")

    print("\n" + "=" * 90)
    print("6. AMBIENTE COMPUTACIONAL E VERSÕES")
    print("=" * 90)
    print(f"Python:       {platform.python_version()}")
    print(f"xgboost:      {xgb.__version__}")
    print(f"shap:         {shap.__version__}")
    print(f"optuna:       {optuna.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"pandas:       {pd.__version__}")
    print(f"numpy:        {np.__version__}")


if __name__ == "__main__":
    main()
