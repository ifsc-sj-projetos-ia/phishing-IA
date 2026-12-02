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

## Lista Tranco (exemplos legítimos extras)

[Tranco](https://tranco-list.eu/) é um ranking acadêmico dos domínios mais
acessados, resistente a manipulação (Le Pochat et al., *Tranco: A
Research-Oriented Top Sites Ranking Hardened Against Manipulation*, NDSS 2019).
Usamos a versão fixa `JZYLY` (<https://tranco-list.eu/list/JZYLY/1000000>),
salva em `data/raw/tranco_JZYLY.csv`:

- os 50 mil primeiros domínios entram no treino como legítimos, exceto os que já
  aparecem na PhiUSIIL;
- os 10 mil primeiros formam a lista de reputação da página, exceto os que a
  PhiUSIIL rotula como phishing.

Motivo: os legítimos da PhiUSIIL quase não incluem marcas muito conhecidas, e o
modelo passava a desconfiar justamente delas.

## Obtenção reproduzível

    python -m src.data

O comando usa ucimlrepo.fetch_ucirepo(id=967), confere esquema, rótulos,
235.795 linhas e contagens de classe, e grava apenas URL,label em
data/raw/phiusiil_urls.csv. Em seguida, baixa a lista Tranco fixa. Para atualizar deliberadamente o cache, use --force.

Se a API estiver indisponível, baixe PhiUSIIL_Phishing_URL_Dataset.csv pela
página oficial e execute:

    python -m src.data --csv "caminho/PhiUSIIL_Phishing_URL_Dataset.csv"

Os arquivos brutos são ignorados pelo Git. Fonte, autores,
licença, data, contagens e SHA-256 da cópia reduzida ficam em
reports/results/dataset_metadata.json. Nenhuma URL é incluída em relatórios
versionados.

## Representação do modelo final

O modelo publicado usa apenas o **domínio registrável** de cada URL. O motivo é
o atalho da fonte: todas as URLs legítimas têm `www.` e nenhuma tem caminho
(veja reports/figures/shortcut_formatting.png). O domínio passa por um TF-IDF de
n-gramas de 2 a 5 caracteres (analisador `char_wb`, 50 mil termos).

## O que chega à página

A página publicada carrega só `docs/model.json`, gerado por `python -m src.train`.
Ele contém os pesos do modelo (vocabulário de 50 mil n-gramas, IDF, coeficientes,
intercepto e limiar de 0,6), as regras de sufixo público para extrair o domínio
e a lista de reputação (9.773 domínios do top 10 mil da Tranco, após as
exclusões acima). Nenhuma URL da PhiUSIIL vai para o navegador.

O número "Treinado com 217.983 domínios" exibido na página é o `final_domains`
de `reports/results/data_audit.json`: 175.389 domínios da PhiUSIIL mais 42.594
da Tranco. As fontes e licenças dos dados também são citadas no rodapé da página.
A página apresenta só o modelo final; o experimento 1, abaixo, fica documentado
aqui, no README, no relatório e no notebook.

## Características lexicais (experimento 1)

Os 18 sinais abaixo são calculados por src/features.py e usados no experimento
que reproduz o modelo original e mede o atalho.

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
ocorrência. No experimento 1, o domínio registrável forma o grupo da divisão
holdout e de cada dobra de CV. No experimento 2, cada domínio aparece uma única
vez (domínios com os dois rótulos são descartados), e o split é estratificado por
classe e por fonte. Os relatórios agregados em reports/results registram contagens, formatação
por classe e verificações de sobreposição.
