const codecs = new Map();
export function registerQuantization(name, codec) {
  if (!name || !codec || typeof codec.validateTensor !== "function" || typeof codec.decodeBlock !== "function") throw new TypeError("quantization codec requires validateTensor() and decodeBlock()");
  if (codecs.has(name)) throw new Error("quantization codec already registered: " + name);
  codecs.set(name, codec);
}
export function getQuantization(name) {
  const codec = codecs.get(name);
  if (!codec) throw new Error("unsupported quantization: " + name);
  return codec;
}
export function listQuantizations() { return [...codecs.keys()].sort(); }
// Q4_0 and Q4_K are distinct formats; never route one through the other's decoder.
