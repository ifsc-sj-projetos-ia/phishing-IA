# Roteiro da apresentação final (12–14 min)

> Números conferidos com `reports/results/` da execução atual. Atualize este
> roteiro sempre que modelos, dados ou a página mudarem.

**Fio condutor:** *"Nosso primeiro modelo tinha F1 0,83, e estava errado.
Mostramos como descobrimos isso e o que construímos no lugar."*

---

## 1. Pitch: problema e motivação (2 min)

**Slide 1, título:** Detector de phishing por domínio · Victor Lacerda e Lucas de Leon · IFSC

**Slide 2, o problema**
- Mostrar 3 links reais no estilo de golpe brasileiro: `caixa-fgts-saque.online`,
  `pix-receita-gov.site`, `bradesco-seguranca-app.com`.
- Perguntar: "antes de clicar, só temos o texto do link. Dá para desconfiar
  automaticamente?"
- Impacto: o phishing é a porta de entrada da maioria das fraudes digitais; uma
  triagem antes do clique ajuda o usuário comum.

## 2. Abordagem de IA e dados (3 min)

**Slide 3, os dados**
- PhiUSIIL (UCI 967): 235.795 URLs rotuladas (CC BY 4.0).
- Limpeza: normalização, 2.853 duplicatas e 86 linhas conflitantes removidas.

**Slide 4, a descoberta** (figura `reports/figures/shortcut_formatting.png`)
- 100% das URLs legítimas são `https://www.<domínio>`, sem caminho.
- Só 41% das de phishing têm `www.`.
- **Uma regra de uma linha, sem IA, já dá F1 0,75.**
- Frase-chave: "o modelo estava aprendendo o formato da URL, não o golpe".

**Slide 5, a correção**
- Olhar só o **domínio registrável** (`login.banco.com.br/x` → `banco.com.br`).
- Acrescentar 42 mil domínios populares da lista Tranco, porque a base quase não
  tinha marcas conhecidas.
- Modelo: TF-IDF de n-gramas de caracteres + regressão logística. É simples,
  interpretável e roda no navegador.

## 3. Demonstração (5 min)

Abrir <https://ifsc-sj-projetos-ia.github.io/phishing-IA/>. A página "veste" o
detector de clube de pesca: a mosca de pesca de 1850 no topo é a metáfora
(bonita por fora, anzol por dentro).

**Como ler a cena:** ao clicar em "Lançar", a vara arremessa, a boia cai no lago
e o anzol afunda até a profundidade do score. A linha pontilhada a 60% é o
limiar: se o anzol passar dela, um peixe vem nadando, morde o anzol e a boia
mergulha ("fisgou"). Ao recolher a linha, o peixe sai da água pendurado na vara
e o resultado aparece embaixo. Se o domínio for legítimo, o anzol volta vazio.

| # | Entrada (botões de exemplo) | Resultado esperado | O que falar |
| - | --- | --- | --- |
| 1 | `caixa-fgts-saque.online` | Fisgou: possível phishing (≈97%) | Mostrar o anzol afundando, o peixe mordendo e os pedaços em laranja |
| 2 | `appleid-verify-login.com` | Fisgou (≈99%) | Marca + "verify/login" |
| 3 | `https://www.wikipedia.org/wiki/Phishing` | Águas conhecidas | Caminho ignorado; lista de reputação Tranco |
| 4 | `ifsc.edu.br` | Água limpa: provavelmente legítimo (≈11%) | O anzol para acima da linha e volta sem peixe; `.edu` puxa para legítimo |
| 5 | `paypal.com.secure-login.xyz` | Fisgou; domínio `secure-login.xyz` | Truque clássico: a marca está no subdomínio |
| 6 | `ftp://exemplo.com` (digitar) | A linha enroscou (URL inválida) | Validação de entrada; a vara só treme |

- Rolar a página e mostrar "A caixa de iscas" (pesos reais do modelo).
- A página fala só do modelo publicado: a história do atalho do `www.` e do F1 0,83 fica nos slides 4 e 6, não no site.
- No fim da página, "Onde o anzol não alcança" reúne as limitações em seis cards, cada um com a resposta curta em destaque (amarelo quando tranquiliza, laranja quando é um limite). Dá para usar esses cards ao vivo no lugar do slide 8.
- Se sobrar tempo, abrir a página no celular: ela foi ajustada para telas a partir de 320px.
- Reforçar: nada sai do navegador, porque a página carrega o modelo (`model.json`) e calcula localmente.
- Opcional, se houver tempo: abrir o notebook no Colab e mostrar a tabela de comparação.
- **Plano B, sem internet:** rodar `python -m http.server -d docs 8000` antes da aula e ter screenshots prontos. As fontes vêm do Google Fonts; sem internet, a página usa uma fonte do sistema.

## 4. Resultados, lições e próximos passos (3 min)

**Slide 6, comparação** (tabela do README)

| | F1 teste |
| --- | ---: |
| Regra `sem www.` (sem IA) | 0,75 |
| Floresta na URL completa (original) | 0,83 ⚠️ inflado |
| **N-gramas + reg. logística no domínio** | **0,55** (precisão 0,57, recall 0,53, AUC 0,81) |

- Ajuste de limiar (0,5 → 0,6): falsos positivos em sites populares caíram de 28% para 17%.
- O modelo aprendeu TLDs gratuitos e abusados (`.ga`, `.cf`, `.ml`, `.gq`) como suspeitos, e `.gov`/`.edu` como confiáveis.

**Slide 7, lições aprendidas**
1. Métrica alta não é modelo bom: auditar a base antes de treinar.
2. Um número menor e honesto vale mais que um número maior e enganoso.
3. Sistemas reais combinam modelo e reputação, e fizemos o mesmo.

**Slide 8, ética e limitações** (o mesmo conteúdo dos cards "Onde o anzol não alcança" da página)
- Viés: legítimos vêm de rankings de popularidade, então sites pequenos e novos são acusados injustamente.
- Golpes em plataformas legítimas (Google Sites, Firebase) não são vistos.
- Privacidade: o processamento é local e o caminho/query, onde ficam os tokens, é descartado.
- É uma ferramenta de triagem, não de bloqueio.

**Slide 9, próximos passos**
- Validação temporal com feeds recentes (PhishTank, OpenPhish).
- Calibração do score.
- Sinais além do texto, como a idade do domínio, sem perder a privacidade.

---

## Perguntas prováveis

- **"Por que o F1 caiu de 0,83 para 0,55?"** O 0,83 media o formato `www.` da
  base. A regra trivial já fazia 0,75. O 0,55 mede o problema real.
- **"Por que regressão logística e não deep learning?"** Ela venceu a CV entre
  os candidatos, é interpretável (mostramos os trechos) e cabe em 1,5 MB no
  navegador. Com ~200 mil domínios curtos, o ganho de uma rede seria marginal.
- **"Como garantem que o JavaScript dá o mesmo resultado do Python?"**
  `tests/test_web.py` compara o domínio e o score do Node com o do scikit-learn
  (diferença < 1e-4), e o CI roda esse teste.
- **"Teve vazamento entre treino e teste?"** Não. No experimento 1, o split é
  agrupado por domínio. No 2, cada domínio aparece uma única vez. O limiar foi
  escolhido só no treino.
- **"Por que `google.com` não está na lista de reputação?"** A base rotula como
  phishing páginas hospedadas em serviços do Google, então ele foi excluído por
  precaução.

## Checklist antes da aula
- [ ] GitHub Pages publicado e testado no celular (se aparecer a versão antiga, Ctrl+Shift+R: o GitHub Pages guarda os arquivos por até 10 min)
- [ ] Notebook executado no Colab pelo menos uma vez
- [ ] Servidor local + screenshots como plano B
- [ ] Ensaio cronometrado (meta: 13 min)
- [ ] Dividir as falas: quem apresenta cada bloco
