# Relatório curto — triagem de phishing por URL

## 1. Escopo e requisitos funcionais

O problema abordado é a triagem de um link suspeito antes que a pessoa o acesse.
A interface recebe uma URL HTTP/HTTPS, inclusive sem esquema e inédita para o
treino, extrai sinais localmente e apresenta a classificação real de um modelo e
um score. Não há preenchimento manual de atributos ou upload de CSV.

O protótipo não abre o endereço, faz scraping, consulta DNS/WHOIS, certificado ou
reputação, nem armazena a entrada. Baseline, árvore e floresta, avaliação,
gráficos e persistência reaproveitam a estrutura anterior; aquisição,
características, grupos, inferência e interface foram adaptados ao novo contrato.

## 2. Dados e metodologia

Foi usado PhiUSIIL Phishing URL (Website), UCI 967, de Arvind Prasad e Shalini
Chandra (2024), CC BY 4.0. Das 54 variáveis de entrada da publicação, somente URL
foi usada, junto ao alvo label. A base possui 235.795 linhas: 100.945 phishing e
134.850 legítimas. O mapeamento original 0=phishing e 1=legítimo foi invertido
explicitamente para a classe positiva interna 1=phishing.

Dezoito sinais lexicais são recalculados a partir do texto: comprimentos,
subdomínios, dígitos, caracteres especiais, caminho/query, IP e porta. Esquema e
fragmento são excluídos; IDN e host são normalizados. O snapshot local da Public
Suffix List agrupa por domínio registrável sem rede.

A limpeza removeu 86 linhas de 43 URLs canônicas conflitantes e 2.853 duplicatas,
restando 232.856 registros e 175.466 domínios. Uma dobra agrupada próxima de 20%
reservou 46.748 registros para teste; 186.108 ficaram no treino. Não houve
sobreposição de domínio ou URL canônica. Hiperparâmetros foram escolhidos por F1
de phishing em CV agrupada de três dobras no treino, com semente 42. O teste foi
consultado apenas depois da seleção.

## 3. Resultados observados

O Dummy obteve F1 médio 0,0000. A árvore de decisão obteve 0,7886 ± 0,0245 e a
Random Forest, 0,7925 ± 0,0305. A floresta foi escolhida com 120 árvores,
profundidade sem limite e folha mínima 3.

No teste reservado, foram medidos acurácia 0,8707, precisão de phishing 0,9302,
recall 0,7502, F1 0,8305 e ROC-AUC 0,9040. A matriz contém 25.896 verdadeiros
negativos, 1.112 falsos positivos, 4.931 falsos negativos e 14.809 verdadeiros
positivos. Inferir as 46.748 linhas levou 0,3262 s nessa execução
(0,0070 ms/linha, aproximadamente).

Os resultados representam uma partição por domínio dessa coleta histórica. Eles
não demonstram desempenho em toda a internet, independência entre campanhas,
generalização temporal ou validação externa.

## 4. Ética, privacidade e limitações

A auditoria encontrou um atalho potencial: todas as URLs legítimas da fonte estão
sem caminho e query, enquanto 27.456 URLs phishing têm caminho e 6.079 têm query.
Tornar a representação independente do esquema reduz um viés de formatação, mas
não elimina esse nem outros vieses de seleção/coleta. Características e
importâncias representam associações, não explicações causais.

A coleta é histórica e ameaças mudam. Uma análise exclusivamente lexical não vê
conteúdo, redirecionamentos, infraestrutura comprometida ou reputação; URLs novas
podem seguir padrões diferentes. Não houve validação temporal nem externa. O
score da floresta não foi calibrado e não é probabilidade real de fraude.

Falsos negativos podem expor pessoas a golpe e falsos positivos podem desacreditar
recursos legítimos. Portanto, a ferramenta não deve liberar, bloquear ou garantir
segurança automaticamente. É uma triagem educacional que exige revisão humana e,
em uso real, mecanismos atualizados adicionais.

URLs submetidas ficam apenas em memória, não são abertas, registradas em logs,
relatórios ou enviadas a terceiros. Ainda assim, o usuário deve evitar colar
credenciais ou tokens presentes na query. Os resultados versionados são somente
agregados. A licença MIT cobre o código; a base e sua atribuição permanecem sob
CC BY 4.0.
