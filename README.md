# Detector de phishing por domínio

**Demo:** <https://ifsc-sj-projetos-ia.github.io/phishing-IA/> ·
**Notebook:** [abrir no Colab](https://colab.research.google.com/github/ifsc-sj-projetos-ia/phishing-IA/blob/main/notebooks/phishing_colab.ipynb)

Protótipo acadêmico (IFSC, Introdução à Ciência de Dados) que faz a **triagem de
links suspeitos antes do clique**. A pessoa cola uma URL e recebe uma
classificação de um modelo de Machine Learning, junto com os trechos do domínio
que mais pesaram na decisão. Tudo roda no navegador: o link não é aberto, enviado
nem armazenado.

## Problema e motivação

Phishing é a porta de entrada mais comum de golpes digitais. No Brasil, golpes
usam nomes como `caixa-fgts-saque.online` ou `pix-receita-gov.site`. Antes de
clicar, o usuário só tem o texto do link. A pergunta do projeto é: **o texto do
domínio, sozinho, carrega sinal suficiente para alertar sobre golpe?**

A resposta foi "sim, em parte". O caminho até ela revelou um problema comum em
ciência de dados: uma base pública com **atalho escondido**, que faz o modelo
parecer muito melhor do que é.

## Dados

| Fonte | Uso | Licença |
| --- | --- | --- |
| [PhiUSIIL Phishing URL, UCI 967](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset) (Prasad & Chandra, 2024) | 235.795 URLs rotuladas; só as colunas `URL` e `label` | CC BY 4.0 |
| [Lista Tranco](https://tranco-list.eu/) (Le Pochat et al., NDSS 2019), versão fixa `JZYLY` | 50 mil domínios mais acessados como exemplos legítimos extras; top 10 mil como lista de reputação | uso livre para pesquisa |

**Tratamento:**
1. Normalização da URL: host em minúsculas, IDN para punycode, sem esquema e
   sem fragmento.
2. Remoção de 2.853 duplicatas e das 86 linhas de URLs com rótulos conflitantes.
3. Redução de cada URL ao **domínio registrável** (`login.banco.com.br/x` →
   `banco.com.br`), usando a Public Suffix List offline. Domínios conflitantes
   (77) são descartados.
4. Inclusão de 42.594 domínios populares da Tranco que não aparecem na
   PhiUSIIL.

Resultado: 217.983 domínios (174.590 legítimos, 43.393 phishing). Detalhes em
[data/README.md](data/README.md).

### O atalho descoberto

![Atalho de formatação](reports/figures/shortcut_formatting.png)

Na PhiUSIIL, **100% das URLs legítimas são exatamente `https://www.<domínio>`**:
todas têm `www.` e nenhuma tem caminho ou query. Entre as de phishing, só 41%
têm `www.` e 27% têm caminho. Por isso, uma **regra de uma linha, sem IA**
("sem `www.` = phishing") já alcança F1 0,75 com precisão 1,00.

## Modelo e resultados

Dois experimentos, com seleção por F1 da classe phishing em validação cruzada de
3 dobras (somente no treino, `random_state=42`) e teste reservado de 20%
consultado uma única vez.

| Experimento | Modelo | F1 CV | F1 teste |
| --- | --- | ---: | ---: |
| Regra `sem www.` | sem aprendizado | — | 0,75 |
| 1. URL completa (18 sinais lexicais) | Dummy | 0,00 | — |
| | Árvore de decisão | 0,79 | — |
| | Floresta aleatória (modelo original) | 0,79 | 0,83 ⚠️ |
| 2. **Domínio registrável** | Dummy | 0,00 | — |
| | Floresta (18 sinais do domínio) | 0,16 | — |
| | **N-gramas de caracteres (TF-IDF) + Regressão logística** | **0,53** | **0,55** |

⚠️ O F1 0,83 do experimento 1 está **inflado pelo atalho**: o modelo aprende o
formato `www.`, não o golpe. Na prática, marcaria `github.com/usuario/repo` como
phishing. O experimento 2 remove o atalho; o número menor é o desempenho honesto.

**Modelo final:** TF-IDF de n-gramas de 2 a 5 caracteres (50 mil termos) +
regressão logística (`C=1`, classes balanceadas). O limiar de 0,6 foi escolhido
por predições fora-da-dobra do treino.

| Métrica (teste, 43.597 domínios) | Valor |
| --- | ---: |
| F1 phishing | 0,551 |
| Precisão / Recall | 0,571 / 0,532 |
| ROC-AUC | 0,811 |
| F1 só na parte PhiUSIIL | 0,603 |
| Falsos positivos em domínios populares (Tranco) | 17,2% (28,2% com limiar 0,5) |

O que o modelo aprendeu
([top_ngrams.json](reports/results/top_ngrams.json)):
- **Puxam para phishing:** TLDs gratuitos e abusados (`.ga`, `.cf`, `.ml`,
  `.gq`), termos como `nft`.
- **Puxam para legítimo:** `.gov`, `.edu`, `.jp`, `.ie`.

Entre os erros, aparecem domínios populares curtos marcados como suspeitos, como
`instagram.com` e `gmail.com`
([error_analysis.json](reports/results/error_analysis.json)). Por isso a demo
consulta primeiro a lista dos 10 mil domínios mais acessados.

![Comparação dos modelos](reports/figures/model_comparison.png)
![Matriz de confusão](reports/figures/confusion_matrix.png)

## Como executar

**Opção 1: navegador.** Abra a [demo](https://ifsc-sj-projetos-ia.github.io/phishing-IA/).
Ao clicar em "Lançar", uma vara de pesca arremessa a boia e o anzol afunda até a
profundidade do score. Se passar da linha do limiar (60%), um peixe morde e o
resultado é "possível phishing". A página também mostra os n-gramas com mais peso
no modelo e, em cards, as limitações que o usuário precisa conhecer. Ela funciona
em telas a partir de 320px e apresenta só o modelo publicado; a comparação com o
primeiro experimento fica neste README, no relatório e no notebook.

**Opção 2: Colab.** Abra o [notebook](https://colab.research.google.com/github/ifsc-sj-projetos-ia/phishing-IA/blob/main/notebooks/phishing_colab.ipynb)
e use *Ambiente de execução → Executar tudo* (≈5 min).

**Opção 3: local** (Python 3.12; Node.js opcional, para o teste da página):

    python3 -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m src.data                 # baixa PhiUSIIL e Tranco para data/raw/
    python -m src.train                # experimentos, figuras e docs/model.json (≈3 min)
    python -m pytest                   # testes offline
    python -m http.server -d docs 8000 # demo em http://localhost:8000

Se a API da UCI falhar, baixe o CSV oficial e use
`python -m src.data --csv caminho/PhiUSIIL_Phishing_URL_Dataset.csv`.

## Estrutura

    src/data.py          aquisição e validação (PhiUSIIL + Tranco)
    src/features.py      normalização da URL e 18 sinais lexicais
    src/preprocess.py    limpeza, split agrupado por domínio e base de domínios
    src/train.py         experimentos, ajuste de limiar e exportação para a web
    src/evaluate.py      métricas e figuras
    docs/                página do GitHub Pages: index.html, app.mjs (interface e animação),
                         detector.mjs (inferência), model.json, assets/ (gravuras e fotos)
    notebooks/           notebook executável no Colab
    reports/             resultados agregados e figuras
    docs/relatorio.md    escopo, requisitos e análise ética
    docs/apresentacao.md roteiro da apresentação final

A página reimplementa em JavaScript o TF-IDF e a regressão logística do
scikit-learn. O teste `tests/test_web.py` garante que o domínio extraído e o
score sejam os mesmos nas duas implementações (diferença máxima < 1e-4).

## Uso responsável

É uma ferramenta de **triagem educacional**: não libera nem bloqueia links. Falsos
negativos deixam golpes passarem, e falsos positivos podem acusar sites
legítimos. A análise ética completa está em [docs/relatorio.md](docs/relatorio.md).

## Autores e licença

Victor Lacerda e Lucas de Leon — IFSC, 2026. Código sob [MIT](LICENSE). Os dados mantêm
suas próprias licenças (PhiUSIIL: CC BY 4.0; Tranco: citar Le Pochat et al.,
2019).
