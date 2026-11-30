# Relatório curto — Detector de Sites de Phishing com Machine Learning

## 1. Escopo e requisitos

Este projeto acadêmico investiga classificação binária de registros associados a
phishing e sites legítimos. Seu objetivo é demonstrar um fluxo completo e
reproduzível de aprendizado supervisionado: obter e auditar dados oficiais,
comparar uma referência mínima e classificadores clássicos, selecionar um modelo
sem consultar o teste e apresentar inferências em uma interface local.

O escopo é deliberadamente restrito aos 30 atributos inteiros que já acompanham a
base. O sistema não recebe URL bruta, não acessa sites, não faz scraping, WHOIS ou
DNS e não tenta inventar atributos ausentes. Também não oferece autenticação,
banco de dados, API pública ou monitoramento. Trata-se de um protótipo educacional,
não de um mecanismo de proteção pronto para produção.

Os requisitos funcionais implementados foram: obter ou importar e validar a base;
auditar ausências, classes e repetições; preparar uma divisão sem compartilhar
vetores idênticos; treinar baseline, árvore e floresta; ajustar hiperparâmetros com
validação agrupada; calcular métricas e analisar erros; persistir o modelo e seus
metadados; prever registros com esquema validado; e fornecer interface para amostra
de teste ou CSV. Testes automatizados usam apenas dados sintéticos pequenos e não
dependem da rede ou do modelo final.

## 2. Dados e metodologia

Foi usado *Phishing Websites*, de Rami Mohammad e Lee McCluskey (2012), UCI ID
327, DOI 10.24432/C51W2X, sob CC BY 4.0. A cópia baixada em 30/11/2026 possui
11.055 registros, 30 entradas inteiras, uma coluna-alvo e nenhuma ausência. O alvo
original `-1 = phishing` e `1 = legítimo` foi convertido, depois da conferência da
documentação, para `1 = phishing` e `0 = legítimo`; assim, phishing é a classe
positiva das métricas.

A auditoria identificou 5.206 linhas duplicadas depois da primeira ocorrência,
7.884 registros em vetores de entrada repetidos e 64 vetores associados aos dois
rótulos, envolvendo 357 linhas. Esses conflitos podem representar casos distintos
que se tornam indistinguíveis pelas variáveis fornecidas. Para não descartar
informação sem evidência, todos foram mantidos. Cada vetor idêntico recebeu um
identificador de grupo e permaneceu integralmente em uma única partição/dobra.

Uma das cinco dobras de `StratifiedGroupKFold`, escolhida pela proximidade do
tamanho de 20% e da proporção global, reservou 2.191 registros para teste; 8.864
ficaram para treino. A seleção usou somente validação cruzada de cinco dobras no
treino, também estratificada por grupos e com `random_state=42`. A métrica primária
foi F1 de phishing, que equilibra precisão e recall. O teste foi preservado até a
escolha definitiva.

Foram comparados `DummyClassifier` de classe mais frequente, árvore de decisão e
Random Forest. Para a árvore foram testados `max_depth` 5, 10 e sem limite e
`min_samples_leaf` 1 e 5. Para a floresta, 100/200 árvores, profundidade 10/sem
limite e folha mínima 1/3. Não houve normalização, pois os modelos de árvore não
dependem de escala. Valores `-1`, `0` e `1` dos atributos foram mantidos conforme
as categorias originais, sem tratá-los como ausentes ou convertê-los genericamente
em variáveis binárias.

## 3. Resultados e interpretação

O baseline obteve F1 0,0000 porque sempre escolheu a classe legítima, majoritária.
A árvore padrão atingiu 0,9149 ± 0,0087; a ajustada, 0,9259 ± 0,0090; a floresta
padrão, 0,9456 ± 0,0055; e a floresta ajustada, 0,9468 ± 0,0063. Como a última
teve o maior F1 médio na validação, foi selecionada com 200 árvores, sem limite
de profundidade e `min_samples_leaf=1`, e então reajustada sobre todo o treino.

No teste reservado, a floresta obteve acurácia 0,9617, precisão de phishing
0,9765, recall 0,9364, F1 0,9560 e ROC-AUC 0,9952. A matriz registrou 1.194
legítimos corretos, 913 casos de phishing corretos, 22 falsos positivos e 62
falsos negativos. Um falso negativo pode deixar passar um caso de phishing; um
falso positivo pode gerar alerta indevido para um registro legítimo. Esses custos
justificam apresentar ambas as contagens, e não somente acurácia. Não foi ajustado
limiar depois de observar o teste.

Os resultados são evidência sobre esta partição histórica, não uma meta exigida
pelo IFSC nem garantia de generalização. Os CSV/JSON, predições, erros, tempos e
gráficos foram preservados em `reports/`; o modelo local e as amostras da interface
são reproduzidos por `python -m src.train`.

## 4. Aspectos éticos e limitações

A coleta é histórica e o perfil das ameaças pode mudar (*concept drift*). Não foi
feita validação externa ou temporal, portanto não é possível afirmar que o
desempenho se mantenha em sites atuais. A representatividade depende das fontes e
regras usadas na coleta. Possíveis vieses podem decorrer do modo de obtenção dos
casos e de atributos vinculados a serviços da época; o experimento não prova que
esses riscos tenham causado um erro específico.

As variáveis são indicadores derivados e não permitem extrapolar o modelo para
qualquer URL. Alguns atributos dependem de informação de domínio, tráfego,
indexação e relatórios; suas importâncias, se analisadas, seriam associações e não
relações causais. A existência de vetores iguais com rótulos opostos também mostra
que as 30 entradas não separam todos os casos.

Falsos negativos podem expor pessoas a fraude, enquanto falsos positivos podem
bloquear ou desacreditar recursos legítimos. Por isso, nenhuma decisão automática
de acesso deve ser tomada apenas com este protótipo. As probabilidades da Random
Forest não foram calibradas; a interface as identifica como estimativas, não como
risco absoluto ou garantia.

O projeto não solicita credenciais ou dados pessoais, não visita os endereços
representados e não armazena CSV enviado. O uso responsável limita-se ao ensino e
à experimentação controlada, com revisão humana e ferramentas atuais em cenários
reais. A base e seus autores são atribuídos conforme CC BY 4.0; a licença MIT cobre
somente o código.
