# Dados

## Origem e licença

Este projeto usa **Phishing Websites**, de Rami Mohammad e Lee McCluskey,
disponibilizado pelo UCI Machine Learning Repository (ID 327). A base foi criada
em 2012 e disponibilizada pela UCI em 2015.

- Página: <https://archive.ics.uci.edu/dataset/327/phishing+websites>
- DOI: <https://doi.org/10.24432/C51W2X>
- Licença dos dados: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Citação: Mohammad, R. & McCluskey, L. (2012). *Phishing Websites*
  [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C51W2X.

A licença MIT do repositório cobre somente o código. A base continua sob CC BY
4.0 e requer a atribuição acima.

## Obtenção

Na raiz do projeto, execute:

```bash
python -m src.data
```

O comando usa `ucimlrepo`, valida a resposta antes de salvar e cria
`data/raw/phishing_websites.csv`. O arquivo bruto é ignorado pelo Git. Se a cópia
existir, o comando a reutiliza sem internet; `--force` solicita novo download.
Metadados verificáveis, inclusive data, dimensões, ordem das colunas e SHA-256,
ficam em `reports/results/dataset_metadata.json`.

Como alternativa offline, baixe manualmente o arquivo **Training Dataset.arff**
do pacote oficial da UCI, coloque-o em `data/raw/` e execute:

```bash
python -m src.data --arff "data/raw/Training Dataset.arff"
```

## Esquema e rótulos

A base possui 11.055 registros, 30 entradas inteiras e o alvo `result`. O arquivo
oficial não possui URL bruta. A documentação e o ARFF originais confirmam a
codificação do alvo: `-1` representa phishing e `1` representa legítimo. No
treinamento, e somente depois dessa conferência, o projeto converte para
`1 = phishing` (classe positiva) e `0 = legítimo`.

Os valores `-1`, `0` e `1` dos atributos são categorias definidas pelas regras
de extração originais (em geral phishing/suspeito/legítimo, conforme o atributo),
não valores ausentes nem uma escala universal. Eles são preservados sem
conversão. Os nomes abaixo seguem a API da UCI; descrições resumem o documento
**Phishing Websites Features** incluído no pacote oficial.

| Variável | Indicador codificado descrito pela fonte |
| --- | --- |
| `having_ip_address` | Uso de endereço IP no lugar do nome de domínio |
| `url_length` | Comprimento do endereço |
| `shortining_service` | Uso de serviço de encurtamento |
| `having_at_symbol` | Presença de `@` no endereço |
| `double_slash_redirecting` | `//` em posição indicativa de redirecionamento |
| `prefix_suffix` | Prefixo ou sufixo separado por hífen no domínio |
| `having_sub_domain` | Quantidade de subdomínios |
| `sslfinal_state` | Estado de HTTPS, certificado, emissor e idade |
| `domain_registration_length` | Duração do registro do domínio |
| `favicon` | Origem do favicon em relação ao domínio |
| `port` | Estado de portas consideradas relevantes |
| `https_token` | Token `https` na parte de domínio |
| `request_url` | Objetos externos carregados de outro domínio |
| `url_of_anchor` | Destino e domínio de âncoras |
| `links_in_tags` | Domínio de recursos em tags Meta, Script e Link |
| `sfh` | Conteúdo e domínio do manipulador de formulário |
| `submitting_to_email` | Envio de informações por e-mail |
| `abnormal_url` | Correspondência entre identidade e URL |
| `redirect` | Quantidade de redirecionamentos |
| `on_mouseover` | Alteração da barra de status por `onMouseOver` |
| `rightclick` | Desativação do clique direito |
| `popupwindow` | Solicitação de informações em pop-up |
| `iframe` | Uso de iframe sem borda |
| `age_of_domain` | Idade do domínio |
| `dnsrecord` | Existência de registro DNS |
| `web_traffic` | Tráfego/ranking do site na fonte usada pelo estudo |
| `page_rank` | PageRank da página |
| `google_index` | Presença no índice do Google |
| `links_pointing_to_page` | Quantidade de links que apontam para a página |
| `statistical_report` | Ocorrência em relatórios estatísticos usados pelo estudo |

Alguns atributos dependiam de serviços e informações existentes na época da
coleta. O projeto utiliza apenas os valores tabulares já extraídos: não visita
sites, não consulta WHOIS/DNS e não afirma que as regras permaneçam atuais.
