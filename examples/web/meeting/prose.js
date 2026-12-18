"use strict";

// Presentation only. Use the writer's words and values, including any errors.
// The scoring rule distinguishes a contribution from a minimum rule value.
function writerParagraph({raw, inputs}) {
  const minimum = inputs[0] === "Take the minimum rule value.";
  const lower = text => text.replace(/^[A-Z](?=[a-z])/, c => c.toLowerCase());
  const sentences = [];
  const conclusions = new Set();
  const terms = [];
  const finish = text => sentences.push(/[.!?]$/.test(text) ? text : text + ".");

  function flush() {
    if (terms.length === 2) {
      const [a, b] = terms;
      const link = a.negative === b.negative ? "and" : "while";
      finish(a.text + ", " + link + " " + lower(b.text));
    } else {
      for (const term of terms) finish(term.text);
    }
    terms.length = 0;
  }

  function scalar(name, location, value) {
    const subject = "The " + lower(name) + (location ? " at " + location : "");
    const plural = /s$/i.test(name);
    const verb = minimum ? (plural ? "have a rule value of" : "has a rule value of")
                         : (plural ? "contribute" : "contributes");
    terms.push({text: subject + " " + verb + " " + value, negative: value.startsWith("-")});
  }

  // Combine labelled fields without filling in missing facts from the readers.
  const lines = raw.trim()
    .replace(/^concept name: (.+?)\s+locations?: (token “[^”]+”)\s+contribution: /gim, "$1: $2 → ")
    .replace(/^([^:,\n]+?)(?:: |\s*\n)(?:concept name: \1[,\s]+)?location:? (left|right)[,\s]+contribution:? ([+-]\d+\.\d+)\s*$/gim,
      (_, name, side, value) => name + ": " + value + (lower(name).startsWith(side + " ") ? "" : " at the " + side))
    .split(/\s*[;\n]+\s*/).filter(Boolean);
  const results = new Set(lines.filter(s => /^(?:explanation )?result: /i.test(s))
    .map(s => s.slice(s.indexOf(": ") + 2).replace(/\.$/, "")));
  const multiTarget = new Set();
  for (const line of lines) {
    // Localized terms, with either a list of positions or a trailing location.
    let m = line.match(/^([^:,]+): (?:concept name, )?((?:(?:top|middle|bottom) (?:left|right|center), )+)(?:contribution )?([+-]\d+\.\d+)(?:(?:, | → )(.+?))?\.?$/i);
    if (m) {
      const positions = m[2].slice(0, -2).split(", ");
      scalar(m[1], "the " + positions.join(" and "), m[3]);
      // Some clauses repeat the final result after the signed term.
      if (m[4] && !results.has(m[4])) {
        const extra = m[4].replace(/^favors /, "favoring ");
        terms.at(-1).text += " (" + extra + ")";
      }
      continue;
    }
    m = line.match(/^([^:,]+): ([+-]\d+\.\d+) at ([^.]+)\.?$/);
    if (m) { scalar(m[1], m[3], m[2]); continue; }
    m = line.match(/^([^:,]+), ((?:top|middle|bottom) (?:left|right|center))[:,] (?:score )?([+-]\d+\.\d+)\.?$/i);
    if (m) { scalar(m[1], "the " + m[2], m[3]); continue; }

    // Only collapse repeated values if the writer actually gave the same number.
    m = line.match(/^([^:,]+): (?:score |(?:locations?:? not supplied, )?contribution:? )?([+-]\d+\.\d+)(?:, (?:locations?:? not supplied, )?(?:contribution|rule value): (?:score )?\2)?\.?$/i);
    if (m && !/^(?:result|total|final score|sum|contribution)$/i.test(m[1])) {
      scalar(m[1], "", m[2]);
      continue;
    }
    flush();
    if (results.has(line.replace(/\.$/, ""))) continue;
    m = line.match(/^([^:,]+)(?:: token (“[^”]+”)(?: → |, contribution: )|, )([^,]+) ([+-]\d+\.\d+), ([^,]+) ([+-]\d+\.\d+)\.?$/);
    if (m) {
      const prefix = m[2] ? "At " + m[2] + ", the " : "The ";
      const phrase = prefix + lower(m[1]) + " concept contributes " + m[4] + " to " + m[3] + " and " + m[6] + " to " + m[5];
      if (!multiTarget.has(phrase)) finish(phrase);
      multiTarget.add(phrase);
      continue;
    }
    m = line.match(/^(?:Explanation result|Result|Sum|Final score|Total): (.+?)\.?$/i);
    if (m) {
      const result = m[1];

      const scored = result.match(/^([^,=]+) ([+-]\d+\.\d+)$/);
      if (scored) {
        const label = /^(score|sum)$/i.test(scored[1]) ? lower(scored[1]) : scored[1];
        conclusions.add("The reported " + label + " is " + scored[2]);
      } else {
        conclusions.add((line.startsWith("Sum:") ? "The sum is " : "The reported result is ") + result);
      }
      continue;
    }
    // Preserve unrecognized text, including ambiguous or conflicting claims.
    finish(line);
  }
  flush();
  conclusions.forEach(finish);
  return sentences.join(" ");
}
