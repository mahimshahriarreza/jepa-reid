/* =====================================================================================
   Data loading. The site's data folder is either plain (while building) or encrypted
   (published): every file is AES-GCM encrypted with a key made from the password
   (PBKDF2-SHA256). data/manifest.json says which, and holds the salt and a check value.
   Nothing is ever sent anywhere: files are fetched from this site and decrypted here.
   ===================================================================================== */
window.Data = (() => {
  const BASE = "data/";
  let manifest = null;
  let key = null;
  const cache = new Map();
  const urls = new Map();

  const b64 = {
    enc: (buf) => btoa(String.fromCharCode(...new Uint8Array(buf))),
    dec: (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0)),
  };

  async function init() {
    try {
      const r = await fetch(BASE + "manifest.json", { cache: "no-cache" });
      manifest = r.ok ? await r.json() : { encrypted: false, missing: true };
    } catch (e) {
      manifest = { encrypted: false, missing: true };
    }
    if (manifest.encrypted) {
      const saved = sessionStorage.getItem("reid-key");
      if (saved) {
        try {
          key = await crypto.subtle.importKey("raw", b64.dec(saved), "AES-GCM", true, ["decrypt"]);
          await decrypt(b64.dec(manifest.check));
        } catch (e) {
          key = null;
          sessionStorage.removeItem("reid-key");
        }
      }
    }
    return manifest;
  }

  async function decrypt(bytes) {
    const iv = bytes.slice(0, 12);
    return crypto.subtle.decrypt({ name: "AES-GCM", iv }, key, bytes.slice(12));
  }

  async function unlock(password) {
    const base = await crypto.subtle.importKey("raw", new TextEncoder().encode(password), "PBKDF2", false, ["deriveKey"]);
    const k = await crypto.subtle.deriveKey(
      { name: "PBKDF2", salt: b64.dec(manifest.salt), iterations: manifest.iterations, hash: "SHA-256" },
      base, { name: "AES-GCM", length: 256 }, true, ["decrypt"]);
    const prev = key;
    key = k;
    try {
      await decrypt(b64.dec(manifest.check));          // wrong password -> throws
    } catch (e) {
      key = prev;
      return false;
    }
    sessionStorage.setItem("reid-key", b64.enc(await crypto.subtle.exportKey("raw", k)));
    return true;
  }

  function lock() {
    key = null;
    sessionStorage.removeItem("reid-key");
    for (const u of urls.values()) URL.revokeObjectURL(u);
    urls.clear();
    cache.clear();
  }

  async function bytes(path) {
    if (cache.has(path)) return cache.get(path);
    const p = (async () => {
      const r = await fetch(BASE + path + (manifest.encrypted ? ".enc" : ""));
      if (!r.ok) throw new Error(`${path}: ${r.status}`);
      const buf = new Uint8Array(await r.arrayBuffer());
      return manifest.encrypted ? decrypt(buf) : buf.buffer;
    })();
    cache.set(path, p);
    p.catch(() => cache.delete(path));
    return p;
  }

  async function json(path) {
    return JSON.parse(new TextDecoder().decode(await bytes(path)));
  }

  async function imageURL(path, type = "image/jpeg") {
    if (urls.has(path)) return urls.get(path);
    const u = URL.createObjectURL(new Blob([await bytes(path)], { type }));
    urls.set(path, u);
    return u;
  }

  return {
    init, unlock, lock, bytes, json, imageURL,
    get ready() { return manifest && !manifest.missing && (!manifest.encrypted || !!key); },
    get needsPassword() { return !!(manifest && manifest.encrypted && !key); },
    get manifest() { return manifest; },
  };
})();
