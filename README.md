# Detecção de Fraudes em Cartão de Crédito

Projeto desenvolvido para o desafio de Machine Learning da DIO, focado em classificação binária com dados altamente desbalanceados.

## O Problema e o Desbalanceamento
- A base contém transações reais de cartão de crédito, onde apenas ~0,17% são fraudes (`Class = 1`) e 99,8% são normais (`Class = 0`).
- Em cenários assim, a **acurácia engana**: um modelo que prevê "não é fraude" para tudo atinge mais de 99% de acurácia sem detectar nenhuma fraude.
- Por isso, a avaliação foi focada em **Recall** (quantas fraudes reais o modelo encontrou), **Precisão** (quantas das transações marcadas como fraude eram realmente fraude) e **F1-Score** da classe `1`, além das curvas **ROC** (AUC de `0.93` no baseline) e **Precision-Recall**.

## Preparação dos Dados
- Leitura direta da base via URL com `pandas` (sem subir o arquivo CSV para o repositório).
- Transformação logarítmica (`np.log1p`) e padronização (`StandardScaler`) na coluna `Amount`.
- Divisão entre treino e teste (70/30) utilizando `stratify=y` para manter a proporção original de fraudes nos dois conjuntos.

## Comparação dos Modelos (Classe 1 - Fraude)

| Modelo | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| Regressão Logística (Baseline) | `0.86` | `0.69` | `0.76` |
| Random Forest (`class_weight='balanced'`) | `0.74` | `0.80` | `0.77` |
| Pipeline + Regressão Logística (Limiar 0.3) | `0.79` | `0.66` | `0.72` |
| XGBoost (`scale_pos_weight=10`) | `0.89` | `0.79` | `0.84` |

- **Destaque:** O **Random Forest** atingiu o maior Recall (`0.80`), enquanto o **XGBoost** teve o melhor equilíbrio geral (F1-Score de `0.84`, com `0.89` de precisão e `0.79` de recall).

## Limiar de Decisão
- **Limiar escolhido:** `0.3` (reduzido de `0.5` no `Pipeline` para testar a sensibilidade na detecção de fraudes).

## Gráficos de Avaliação (Regressão Logística)

| Curva ROC | Curva Precision-Recall |
| :---: | :---: |
| ![ROC Curve](assets/roc_curve.png) | ![Precision-Recall Curve](assets/precision_recall_curve.png) |

## Como Executar

1. Clone o repositório e entre na pasta:
   ```bash
   git clone https://github.com/lucasfcupertino/dio-satander-DadosComPython-DeteccaoAnomaliasTransacoesPython.git
   cd dio-satander-DadosComPython-DeteccaoAnomaliasTransacoesPython
   ```
2. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
3. Execute o script principal:
   ```bash
   python main.py
   ```
   Os gráficos de curva ROC e Precision-Recall serão salvos automaticamente na pasta `assets/`.

## Diferenças em relação à aula
- Foram implementados os modelos principais (Regressão Logística, Random Forest e XGBoost), o `Pipeline` com ajuste de limiar e as curvas ROC e Precision-Recall.
- Etapas extras como `GridSearchCV` e explicabilidade com `SHAP` não foram incluídas nesta versão.
