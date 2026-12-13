// Check wordTimes and wordCount in lib/urdu.ts:  npm run timing
import { readFileSync } from "node:fs";
import { Frontend, wordTimes } from "../lib/urdu.ts";

const { symbols, hop, sample_rate } = JSON.parse(readFileSync(new URL("../public/model.json", import.meta.url), "utf8"));
const fe = new Frontend(symbols);
const frames = (text: string, durations: number[]) => wordTimes(fe.phonemize(text).symbols, durations, 1);
const typed = (text: string) => text.split(/\s+/).map((w) => fe.wordCount(w));

// Durations are real model output at speed 1 (frames per symbol, <bos> and <eos> included).
const cases: [string, unknown, unknown][] = [
  ["words meet when <sp> has no frames", frames("aap kaise hain?", [0, 24, 8, 0, 4, 13, 9, 11, 0, 6, 24, 0, 0]), [[0, 32], [32, 69], [69, 99]]],
  ["pauses and punctuation are in no word", frames("shukriya, bohat shukriya!", [15, 15, 11, 7, 4, 7, 5, 19, 27, 5, 8, 4, 9, 7, 0, 7, 9, 7, 4, 7, 6, 22, 0, 22]), [[15, 83], [110, 143], [143, 205]]],
  ["seconds, and int64 durations", wordTimes(["<bos>", "aː", "p", "<eos>"], BigInt64Array.from([75n, 24n, 8n, 0n]), hop / sample_rate).map((w) => w.map((t) => t.toFixed(3))), [["0.800", "1.141"]]],
  ["typed words", typed("mere 125 dost hain. 3.5 — aana-jaana 1,250"), [1, 3, 1, 1, 3, 0, 2, 5]],
];
for (const text of ["mere 125 dost hain.", "shukriya, bohat shukriya!", "wo 3.5 baje aaya - aur gaya... 10,00,000 TV"])
  cases.push([`typed words add up: ${text}`, typed(text).reduce((a, n) => a + n, 0), frames(text, []).length]);

let bad = 0;
for (const [name, got, want] of cases) {
  if (JSON.stringify(got) !== JSON.stringify(want)) { bad++; console.log(`MISMATCH ${name}\n  want: ${JSON.stringify(want)}\n  got:  ${JSON.stringify(got)}`); }
}
console.log(`${cases.length - bad}/${cases.length} match`);
process.exit(bad ? 1 : 0);
