// Inferência no navegador: reproduz o TfidfVectorizer(char_wb) + LogisticRegression
// exportados por src/train.py. Nenhuma requisição é feita para a URL analisada.

const SCHEME_WITH_AUTHORITY = /^([a-z][a-z0-9+.-]*):\/\//i;
const OTHER_SCHEME = /^[a-z][a-z0-9+.-]*:/i;
const HOST_PORT = /^[^/?#]+:\d+(?:[/?#]|$)/;
const IPV4 = /^\d{1,3}(?:\.\d{1,3}){3}$/;

export function prepareModel(raw) {
  return {
    ...raw,
    index: new Map(raw.vocabulary.map((term, position) => [term, position])),
    suffixSet: new Set(raw.suffixes),
    allowSet: new Set(raw.allowlist),
  };
}

export function extractHost(input) {
  const value = String(input ?? "").trim();
  if (!value) throw new Error("Informe uma URL.");
  if (/[\s\u0000-\u001f\u007f]/.test(value)) {
    throw new Error("A URL não pode conter espaços ou caracteres de controle.");
  }
  const scheme = value.match(SCHEME_WITH_AUTHORITY);
  if (scheme && !/^https?$/i.test(scheme[1])) {
    throw new Error("Somente URLs HTTP ou HTTPS são aceitas.");
  }
  if (!scheme && OTHER_SCHEME.test(value) && !HOST_PORT.test(value)) {
    throw new Error("Somente URLs HTTP ou HTTPS são aceitas.");
  }
  let url;
  try {
    url = new URL(scheme ? value : `http://${value}`);
  } catch {
    throw new Error("A URL não possui um host válido.");
  }
  const host = url.hostname.replace(/\.$/, "").toLowerCase();
  if (!host) throw new Error("A URL não possui um host válido.");
  return host;
}

// Mesmo algoritmo do tldextract (somente seção ICANN da Public Suffix List).
export function registeredDomain(host, suffixSet) {
  if (IPV4.test(host) || host.startsWith("[")) return host;
  const labels = host.split(".");
  let start = labels.length;
  for (let i = 0; i < labels.length; i += 1) {
    const candidate = labels.slice(i).join(".");
    if (suffixSet.has(`!${candidate}`)) { start = i + 1; break; }
    if (suffixSet.has(candidate)) { start = i; break; }
    if (i + 1 < labels.length && suffixSet.has(`*.${labels.slice(i + 1).join(".")}`)) {
      start = i; break;
    }
  }
  if (start === 0 || start === labels.length) return host;
  return labels.slice(start - 1).join(".");
}

function charWbNgrams(text, [minN, maxN]) {
  const grams = [];
  for (const word of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    const padded = ` ${word} `;
    for (let n = minN; n <= maxN; n += 1) {
      let offset = 0;
      grams.push(padded.slice(offset, offset + n));
      while (offset + n < padded.length) {
        offset += 1;
        grams.push(padded.slice(offset, offset + n));
      }
      if (offset === 0) break;
    }
  }
  return grams;
}

export function scoreDomain(model, domain) {
  const counts = new Map();
  for (const gram of charWbNgrams(domain, model.ngram_range)) {
    const position = model.index.get(gram);
    if (position !== undefined) counts.set(position, (counts.get(position) ?? 0) + 1);
  }
  const weights = [];
  let norm = 0;
  for (const [position, count] of counts) {
    const tf = model.sublinear_tf ? 1 + Math.log(count) : count;
    const value = tf * model.idf[position];
    weights.push([position, value]);
    norm += value * value;
  }
  norm = Math.sqrt(norm) || 1;
  let logit = model.intercept;
  const contributions = weights.map(([position, value]) => {
    const contribution = (model.coef[position] * value) / norm;
    logit += contribution;
    return { ngram: model.vocabulary[position], contribution };
  });
  contributions.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  return { score: 1 / (1 + Math.exp(-logit)), contributions };
}

export function analyze(model, input) {
  const host = extractHost(input);
  const domain = registeredDomain(host, model.suffixSet);
  if (model.allowSet.has(domain)) {
    return { host, domain, known: true, score: null, phishing: false, contributions: [] };
  }
  const { score, contributions } = scoreDomain(model, domain);
  return { host, domain, known: false, score, phishing: score >= model.threshold, contributions };
}
