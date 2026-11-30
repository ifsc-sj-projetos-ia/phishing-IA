# Detector de Sites de Phishing com Machine Learning

Protótipo acadêmico que compara classificadores supervisionados para distinguir
registros de phishing e registros legítimos a partir de **30 características
tabulares já extraídas**. O projeto demonstra um pipeline reproduzível de dados,
validação agrupada, seleção de modelo, avaliação e inferência local.

> O sistema não recebe nem analisa URLs brutas, não visita sites e não substitui
> ferramentas profissionais de segurança. Sua saída é uma estimativa educacional,
> não uma garantia de que um site seja seguro ou malicioso.

## Problema e objetivo

Páginas de phishing podem induzir pessoas a fornecer informações sensíveis. O
objetivo é mostrar como modelos clássicos aprendem padrões em indicadores
codificados e comparar seu desempenho de forma verificável. O impacto prático
esperado é didático: explorar preparação de dados, classificação binária e os
custos distintos dos erros. Um falso negativo deixa passar um registro de phishing;
um falso positivo sinaliza indevidamente um registro legítimo.

## Dados

Foi usado exclusivamente o conjunto [Phishing Websites, UCI ID
327](https://archive.ics.uci.edu/dataset/327/phishing+websites), de Mohammad e
McCluskey (2012), DOI [10.24432/C51W2X](https://doi.org/10.24432/C51W2X), sob
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). A base possui 11.055
registros, 30 atributos inteiros e nenhum valor ausente. O alvo original usa
`-1 = phishing` (4.898 registros) e `1 = legítimo` (6.157); internamente ele é
convertido para `1 = phishing` e `0 = legítimo`.

A auditoria real encontrou 5.206 linhas duplicadas depois da primeira ocorrência,
7.884 linhas pertencentes a vetores de atributos repetidos e 64 vetores com
rótulos conflitantes (357 linhas). Nenhum registro foi removido: vetores idênticos
foram tratados como grupos indivisíveis na reserva de teste e nas dobras de
validação, impedindo que a mesma entrada apareça nos dois lados. Os códigos
`-1`, `0` e `1` dos atributos foram preservados como categorias definidas pela
fonte; não representam ausência nem uma escala universal.

O dicionário das 30 variáveis, a forma alternativa de importar o ARFF e a
atribuição completa estão em [data/README.md](data/README.md). Os metadados do
download executado, incluindo SHA-256, estão em
[`reports/results/dataset_metadata.json`](reports/results/dataset_metadata.json).

## Abordagem experimental

- Divisão aproximada 80/20 por `StratifiedGroupKFold`, com `random_state=42`:
  8.864 registros de treino e 2.191 de teste. O teste permaneceu reservado até a
  escolha final.
- Validação cruzada estratificada por grupos, com cinco dobras somente no treino.
- Métrica de seleção: F1 da classe positiva phishing.
- Baseline `DummyClassifier(strategy="most_frequent")`, árvore de decisão e
  Random Forest, em configuração padrão e com grades pequenas.
- Árvore: `max_depth` em 5, 10 ou sem limite e `min_samples_leaf` em 1 ou 5.
- Floresta: 100 ou 200 árvores, `max_depth` 10 ou sem limite e
  `min_samples_leaf` 1 ou 3.

Não foi aplicada normalização: os dois classificadores finais são baseados em
árvores e operam diretamente sobre os códigos categóricos. Todos os registros,
inclusive grupos conflitantes, foram preservados e mantidos juntos.

## Resultados observados

Execução local em Python 3.12.3 e scikit-learn 1.5.2, em CPU:

| Modelo | F1 médio na CV | Desvio-padrão |
| --- | ---: | ---: |
| Dummy (mais frequente) | 0,0000 | 0,0000 |
| Árvore (padrão) | 0,9149 | 0,0087 |
| Árvore (ajustada) | 0,9259 | 0,0090 |
| Floresta (padrão) | 0,9456 | 0,0055 |
| **Floresta (ajustada)** | **0,9468** | **0,0063** |

A floresta ajustada (`n_estimators=200`, sem limite de profundidade,
`min_samples_leaf=1`) obteve o maior F1 médio e foi reajustada no treino completo.
Somente então foi avaliada uma vez no teste reservado:

| Métrica de teste | Resultado |
| --- | ---: |
| Acurácia | 0,9617 |
| Precisão de phishing | 0,9765 |
| Recall de phishing | 0,9364 |
| F1 de phishing | 0,9560 |
| ROC-AUC | 0,9952 |
| Falsos positivos | 22 |
| Falsos negativos | 62 |

Os 62 falsos negativos são especialmente relevantes porque representam phishing
classificado como legítimo; os 22 falsos positivos podem gerar alerta e atrito
indevidos. Não houve ajuste de parâmetros ou limiar depois de observar o teste.
Resultados completos e tempos medidos estão em
[`reports/results/`](reports/results/).

![Comparação dos modelos](reports/figures/model_comparison.png)

![Matriz de confusão](reports/figures/confusion_matrix.png)

Esses números medem uma partição da base histórica, não desempenho em sites
atuais. Não foi realizada validação temporal ou externa, e as probabilidades da
floresta não foram calibradas.

## Instalação e reprodução

Foi testado Python 3.12. A partir da raiz de um clone limpo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.data
python -m src.train
python -m pytest
python -m streamlit run app.py
```

No Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.data
python -m src.train
python -m pytest
python -m streamlit run app.py
```

`python -m src.data` valida a resposta antes de gravar e reutiliza o CSV local em
execuções posteriores. Para uso sem acesso à UCI, consulte a importação manual do
ARFF em [data/README.md](data/README.md). `python -m src.train` executa preparação,
CV, seleção, teste final, gráficos e persistência sem etapas ocultas.

O modelo e os dados processados são artefatos reproduzíveis ignorados pelo Git;
portanto, em um clone limpo, execute os comandos de dados e treinamento antes de
abrir a interface. O protótipo oferece:

1. **Analisar exemplo:** escolhe uma amostra do teste, prevê e só então revela o
   rótulo real.
2. **Analisar CSV:** valida até 1.000 registros/1 MB e mostra classe e estimativa de
   phishing. O formato está em [`data/example_input.csv`](data/example_input.csv).

Arquivos enviados não são armazenados. Somente o modelo local gerado pelo projeto
é carregado; artefatos `joblib` enviados por usuários não são aceitos.

## Estrutura

```text
.
├── app.py                    # interface Streamlit
├── src/                      # dados, preparação, treino, avaliação e inferência
├── tests/                    # testes offline com fixtures sintéticas
├── data/                     # documentação, exemplo e caches ignorados
├── models/                   # modelo local ignorado e metadados versionados
├── reports/figures/          # gráficos reais
├── reports/results/          # auditoria, comparações, métricas e erros
├── docs/relatorio.md         # relatório acadêmico curto
└── .github/workflows/tests.yml
```

## Limitações, uso responsável e licença

A base é histórica e pode não representar ameaças atuais; atributos dependem das
regras e fontes da coleta, e vetores iguais podem ter rótulos distintos. O sistema
não extrai atributos de uma URL nova, não coleta credenciais ou dados pessoais e
não deve bloquear/liberar acesso automaticamente. Recomenda-se revisão humana e
fontes atuais em qualquer uso além da demonstração acadêmica.

O [relatório curto](docs/relatorio.md) detalha metodologia, requisitos e aspectos
éticos. O código está sob a licença MIT em [LICENSE](LICENSE); antes da publicação,
o marcador de titularidade no arquivo deve ser substituído pelo nome confirmado do
titular. Os dados permanecem sob CC BY 4.0.
