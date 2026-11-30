# Detector de phishing por URL

Protótipo acadêmico para **triagem de links suspeitos antes do acesso**. A pessoa
cola uma URL HTTP/HTTPS — inclusive uma URL nunca vista no treinamento — e recebe
uma classificação produzida por um modelo de Machine Learning e um score de
phishing. Não é necessário preencher atributos nem enviar CSV.

O endereço é analisado localmente como texto. A aplicação não abre o link, não
consulta DNS/WHOIS, não inspeciona certificado, redirecionamentos ou página e não
armazena a URL. O score não é calibrado e não equivale à probabilidade real de
fraude; o resultado não garante que um site seja seguro ou malicioso.

## Dados e preparação

Foi usado somente URL e label do
[PhiUSIIL Phishing URL (Website), UCI 967](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset),
de Arvind Prasad e Shalini Chandra (2024), sob CC BY 4.0. A cópia oficial tem
235.795 registros: 100.945 phishing (label 0) e 134.850 legítimos (label 1).
O alvo é convertido explicitamente para o contrato interno 1=phishing e
0=legítimo.

O código recalcula 18 sinais lexicais disponíveis em qualquer URL: comprimentos,
subdomínios, dígitos, caracteres especiais, hífens, segmentos de caminho,
parâmetros, IP e porta. Esquema e fragmento não entram na representação; host e
IDN são normalizados. Domínios registráveis são extraídos pelo snapshot offline
do tldextract, sem rede durante treino ou inferência.

Após normalização, foram removidas 2.853 duplicatas e todas as 86 linhas
pertencentes a 43 URLs canônicas com rótulos conflitantes. Restaram 232.856 URLs
e 175.466 grupos de domínio. O holdout contém 46.748 registros e não compartilha
URL canônica nem domínio registrável com o treino.

## Experimento e resultados reais

Foram comparados DummyClassifier, árvore de decisão e Random Forest. A seleção
usou F1 da classe phishing em validação cruzada de três dobras, sempre agrupada
por domínio e somente no treino (random_state=42).

| Modelo | F1 médio na CV | Desvio-padrão |
| --- | ---: | ---: |
| Dummy (prior) | 0,0000 | 0,0000 |
| Árvore de decisão | 0,7886 | 0,0245 |
| **Floresta aleatória** | **0,7925** | **0,0305** |

A floresta escolhida usa 120 árvores, sem limite de profundidade e
min_samples_leaf=3. Avaliação única no teste reservado:

| Métrica | Resultado |
| --- | ---: |
| Acurácia | 0,8707 |
| Precisão de phishing | 0,9302 |
| Recall de phishing | 0,7502 |
| F1 de phishing | 0,8305 |
| ROC-AUC | 0,9040 |
| Falsos positivos | 1.112 |
| Falsos negativos | 4.931 |

Esses números medem generalização para domínios reservados dessa base histórica,
não para toda a internet. Há um viés de formatação relevante: na fonte usada,
nenhuma URL legítima possui caminho ou query, enquanto parte das URLs phishing
possui. Remover o esquema da representação evita um atalho, mas não elimina esse
ou outros vieses de coleta.

![Comparação dos modelos](reports/figures/model_comparison.png)

![Matriz de confusão](reports/figures/confusion_matrix.png)

## Instalação e execução

Testado com Python 3.12. Em um clone limpo:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m src.data
    python -m src.train
    python -m pytest
    python -m streamlit run app.py

No Windows PowerShell, ative com .venv\Scripts\Activate.ps1; os demais
comandos são iguais. A interface abre localmente: cole a URL, clique
**Analisar URL** e leia a classificação e o score.

python -m src.data reutiliza data/raw/phiusiil_urls.csv quando presente. Se a
API da UCI falhar, baixe o CSV oficial e importe:

    python -m src.data --csv "caminho/PhiUSIIL_Phishing_URL_Dataset.csv"

Dados brutos/processados e modelos binários são reproduzíveis e ignorados pelo
Git. Por isso, um clone limpo exige aquisição e treino antes de abrir a interface.
O artefato esperado é models/url_phishing_detector.joblib; o carregamento rejeita
o modelo tabular antigo ou qualquer esquema incompatível.

## Estrutura

    app.py                  interface Streamlit de uma URL
    src/data.py             aquisição e validação do UCI 967
    src/features.py         validação, normalização e sinais lexicais
    src/preprocess.py       deduplicação, auditoria e divisão por domínio
    src/train.py            CV, seleção, treino e persistência
    src/evaluate.py         métricas e gráficos
    src/predict.py          compatibilidade e inferência por URL
    tests/                  testes offline e integração da interface
    reports/                resultados agregados e figuras
    docs/relatorio.md       metodologia, resultados e análise ética

Detalhes da base e das variáveis estão em [data/README.md](data/README.md); a
discussão acadêmica está em [docs/relatorio.md](docs/relatorio.md).

## Uso responsável e licença

Falsos negativos podem deixar passar fraude; falsos positivos podem gerar alerta
indevido. Use o protótipo apenas como triagem educacional, com revisão humana e
ferramentas atuais em aplicações reais. Não cole URLs contendo credenciais,
tokens ou dados pessoais.

O código está sob MIT em [LICENSE](LICENSE), cujo marcador de titularidade ainda
precisa do nome confirmado pelo responsável. A licença MIT não cobre a base
PhiUSIIL, que permanece CC BY 4.0.
