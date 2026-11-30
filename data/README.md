# Dados

## Fonte, licença e esquema usado

O projeto usa **PhiUSIIL Phishing URL (Website)**, UCI ID 967, de Arvind Prasad
e Shalini Chandra (2024).

- Página: <https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset>
- DOI associado: <https://doi.org/10.1016/j.cose.2023.103545>
- Licença dos dados: CC BY 4.0
- Dimensão oficial: 235.795 linhas

Somente as colunas URL e label são copiadas. Todas as demais colunas do CSV
oficial — inclusive domínio, HTML e indicadores de reputação — são descartadas e
jamais entram no modelo. O rótulo original 0=phishing e 1=legítimo é mapeado
para 1=phishing e 0=legítimo internamente.

A licença MIT do repositório cobre o código, não os dados CC BY 4.0.

## Obtenção reproduzível

    python -m src.data

O comando usa ucimlrepo.fetch_ucirepo(id=967), confere esquema, rótulos,
235.795 linhas e contagens de classe, e grava apenas URL,label em
data/raw/phiusiil_urls.csv. Para atualizar deliberadamente o cache, use --force.

Se a API estiver indisponível, baixe PhiUSIIL_Phishing_URL_Dataset.csv pela
página oficial e execute:

    python -m src.data --csv "caminho/PhiUSIIL_Phishing_URL_Dataset.csv"

O arquivo bruto e os dados processados são ignorados pelo Git. Fonte, autores,
licença, data, contagens e SHA-256 da cópia reduzida ficam em
reports/results/dataset_metadata.json. Nenhuma URL é incluída em relatórios
versionados.

## Características recalculadas

Todas as entradas são calculadas por src/features.py sobre a mesma URL disponível
ao usuário.

| Característica | Definição |
| --- | --- |
| url_length | Comprimento da representação canônica sem esquema/fragmento |
| host_length | Comprimento do host normalizado |
| path_length | Comprimento do caminho; vazio vira / |
| query_length | Comprimento da query sem ? |
| subdomain_count | Partes antes do domínio registrável |
| digit_count | Quantidade de dígitos na representação canônica |
| digit_ratio | Proporção de dígitos |
| special_char_count | Quantidade de caracteres não alfanuméricos |
| hyphen_count | Quantidade de hífens |
| dot_count | Quantidade de pontos |
| at_count | Quantidade de @ |
| percent_count | Quantidade de % |
| equals_count | Quantidade de = |
| path_segment_count | Segmentos não vazios do caminho |
| query_parameter_count | Partes da query separadas por & |
| has_ip_host | Indicador de host IPv4/IPv6 literal |
| has_explicit_port | Indicador de porta explícita válida |
| longest_host_label | Comprimento da maior parte do host |

URLs HTTP/HTTPS com ou sem esquema são aceitas; o esquema não vira atributo.
Host é convertido para minúsculas e IDN para punycode, enquanto caminho e query
mantêm caixa e escapes. Fragmentos são removidos porque não são enviados ao
servidor; porta e userinfo permanecem na representação. Espaços internos,
controles, host/porta inválidos, outros protocolos e entradas acima de 8.192
caracteres são rejeitados.

O domínio registrável usa o snapshot público empacotado no tldextract, com
suffix_list_urls=(), cache desativado e sufixos privados excluídos. Assim não há
atualização nem consulta de rede. Para serviços em sufixos privados, o agrupamento
é conservador pelo domínio sob o sufixo público. IP é seu próprio grupo; host sem
sufixo reconhecido usa o host completo.

## Limpeza e divisão

URLs são canonicalizadas sem depender de http/https. Todos os casos de um canônico
observado com os dois rótulos são excluídos; duplicatas restantes mantêm a primeira
ocorrência. O domínio registrável forma o grupo da divisão holdout e de cada dobra
de CV. Os relatórios agregados em reports/results registram contagens, formatação
por classe e verificações de sobreposição.
