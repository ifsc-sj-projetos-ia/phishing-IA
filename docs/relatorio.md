# Relatório — triagem de phishing por domínio

## 1. Escopo e requisitos funcionais

**Problema.** Decidir, antes do clique, se um link merece desconfiança, usando
apenas o texto do endereço.

**Requisitos funcionais:**
- RF1: receber uma URL HTTP/HTTPS, com ou sem esquema, inclusive nunca vista no treino.
- RF2: rejeitar entradas inválidas (outros protocolos, espaços, host inválido) com mensagem clara.
- RF3: classificar o domínio como "possível phishing" ou "provavelmente legítimo" e exibir o score e o limiar.
- RF4: reconhecer domínios populares (top 10 mil da Tranco) sem passar pelo modelo.
- RF5: mostrar os trechos do domínio que mais contribuíram para a decisão.
- RF6: funcionar sem servidor (GitHub Pages) e sem enviar a URL a terceiros.
- RF7: informar na própria página as limitações do modelo (taxa de acerto, viés, golpes em sites legítimos) e funcionar em celulares a partir de 320px.
- RF8: reproduzir o treino e as métricas com um comando (`python -m src.train`) ou pelo notebook no Colab.

**Fora de escopo:** abrir a página, consultar DNS/WHOIS/certificado, bloquear
links automaticamente.

## 2. Dados e metodologia

**Fontes.** PhiUSIIL (UCI 967, CC BY 4.0), com 235.795 URLs; foram usadas apenas
as colunas `URL` e `label`. O rótulo original 0=phishing foi invertido para a
classe positiva interna 1=phishing. Como exemplos legítimos extras, foram usados
50 mil domínios da lista Tranco, na versão fixa `JZYLY`.

**Auditoria.** A inspeção inicial mostrou que 100% das 134.850 URLs legítimas
seguem o formato `https://www.<domínio>`, sem caminho nem query. Entre as
100.945 de phishing, 41% têm `www.`, 27% têm caminho e 6% têm query. Assim, o
formato da URL denuncia o rótulo: a regra "sem `www.` = phishing" atinge F1 0,75
com precisão 1,00, sem nenhum aprendizado.

**Limpeza.**
- Normalização da URL: host em minúsculas, IDN para punycode, sem esquema e sem fragmento.
- Remoção de 2.853 duplicatas e de 43 URLs conflitantes (86 linhas).
- Redução ao domínio registrável pela Public Suffix List offline, descartando 77 domínios conflitantes.
- Exclusão dos domínios da Tranco que já estavam na PhiUSIIL (7.405).

A base final tem 217.983 domínios: 174.590 legítimos e 43.393 phishing.

**Experimentos.**
1. *URL completa:* 18 sinais lexicais (comprimentos, dígitos, hífens, IP, porta,
   caminho etc.), com Dummy, árvore e floresta aleatória. O split e a CV são
   agrupados por domínio, para evitar vazamento.
2. *Domínio registrável:* Dummy, floresta com os 18 sinais, e TF-IDF de n-gramas
   de caracteres (2 a 5) + regressão logística. O split é estratificado por
   classe e por fonte; cada domínio aparece uma única vez.

A seleção usa o F1 de phishing em CV de 3 dobras, só no treino. O limiar foi
escolhido por predições fora-da-dobra do treino, e o teste (20%) foi consultado
uma única vez.

## 3. Resultados

| | F1 | Precisão | Recall | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Regra `sem www.` | 0,752 | 1,000 | 0,603 | — |
| Exp. 1: floresta, URL completa | 0,831 | 0,930 | 0,750 | 0,904 |
| **Exp. 2: n-gramas + reg. logística, domínio** | **0,551** | **0,571** | **0,532** | **0,811** |

O experimento 1 parece melhor, mas está inflado pelo atalho de formatação: a
própria regra trivial já explica a maior parte do F1. Fora da base, URLs
legítimas com caminho (`github.com/usuario/repo`) seriam marcadas como golpe. O
experimento 2 resolve um problema mais difícil e mais honesto.

A floresta sobre sinais do domínio falhou (F1 0,16), porque contagens não
capturam o vocabulário dos golpes. Os n-gramas, por outro lado, aprendem padrões
interpretáveis:
- **Phishing:** TLDs gratuitos e abusados (`.ga`, `.cf`, `.ml`, `.gq`).
- **Legítimo:** `.gov`, `.edu` e TLDs nacionais como `.jp` e `.ie`.

O ajuste de limiar de 0,5 para 0,6 elevou o F1 de 0,535 para 0,551 e reduziu os
falsos positivos em domínios populares de 28% para 17%.

**Análise de erros.** Domínios curtos e de marca (`instagram.com`, `gmail.com`)
são falsos positivos frequentes. Pelo texto, nada os distingue de nomes
aleatórios. Por isso, a demo combina o modelo com a lista de reputação, como
fazem os sistemas reais. `google.com` ficou fora dessa lista porque a PhiUSIIL
rotula como phishing páginas hospedadas em serviços do Google, um exemplo de
como plataformas legítimas são abusadas.

## 4. Ética, vieses e limitações

- **Viés de coleta.** As duas classes vieram de processos diferentes: legítimos
  de rankings de popularidade, phishing de feeds de denúncia. O modelo pode
  aprender "popular vs. impopular" em vez de "seguro vs. golpe". Domínios
  legítimos pequenos, novos ou de países pouco representados tendem a ser
  acusados injustamente. Para um comércio local, isso significa perder
  credibilidade.
- **Atalhos.** Métricas altas não garantem um modelo útil. Este projeto mostra
  um F1 de 0,83 que mede o formato da URL, e não o golpe. Toda base deve ser
  auditada antes do treino.
- **Limitações técnicas.**
  - O modelo vê só o domínio: um golpe hospedado em plataforma legítima ou em
    site comprometido passa despercebido.
  - A base é histórica, e os golpes mudam.
  - O score não é calibrado e não houve validação temporal nem externa.
- **Consequências dos erros.** Um falso negativo pode expor alguém a fraude, e
  um falso positivo pode gerar alarme e descrédito. Por isso, a ferramenta é de
  triagem educacional e não deve bloquear, liberar ou garantir segurança.
- **Privacidade.**
  - A inferência roda localmente no navegador: a URL não é aberta, registrada
    nem enviada.
  - O modelo usa só o domínio, e não o caminho ou a query, onde costumam estar
    tokens e dados pessoais.
  - Os relatórios versionados guardam apenas contagens e domínios públicos
    populares.
- **Licenças.** O código é MIT. A PhiUSIIL é CC BY 4.0, com atribuição aos
  autores. A Tranco é citada conforme pedem seus autores.
