import { StrictMode, useEffect, useRef, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import { addPhoto, deletePhoto, getInfo, listPhotos, picture, searchPhoto, searchWords, similarTo, type Info, type Photo } from "./api";
import "./styles.css";

const TYPES = "image/jpeg,image/png,image/webp";
type Results = { title: string; photos: Photo[] };
type Upload = { done: number; total: number; repeats: number; failed: string[] };

const count = (n: number) => `${n.toLocaleString()} ${n === 1 ? "photo" : "photos"}`;

function Grid({ photos, onOpen }: { photos: Photo[]; onOpen: (photo: Photo) => void }) {
  return (
    <ul className="grid">
      {photos.map((photo) => (
        <li key={photo.id}>
          <button onClick={() => onOpen(photo)} title={photo.name}>
            <img src={picture(photo.id, "thumb")} alt={photo.name} loading="lazy" />
          </button>
        </li>
      ))}
    </ul>
  );
}

function Viewer({ photo, info, onClose, onSimilar, onDelete }: {
  photo: Photo; info: Info; onClose: () => void; onSimilar: () => void; onDelete: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [sure, setSure] = useState(false);
  const credit = info.credits[photo.name];
  useEffect(() => {
    const box = dialog.current!;
    box.showModal();
    return () => box.close();
  }, []);
  return (
    <dialog ref={dialog} aria-label={photo.name} onCancel={(e) => { e.preventDefault(); onClose(); }}
      onClick={(e) => e.target === dialog.current && onClose()}>
      <img src={picture(photo.id, "full")} alt={photo.name} width={photo.width} height={photo.height} />
      {credit ? (
        <p>
          Photo by <a href={credit.url} target="_blank" rel="noreferrer">{credit.author}</a>, resized,{" "}
          <a href="https://creativecommons.org/licenses/by/2.0/" target="_blank" rel="noreferrer">CC BY 2.0</a>
        </p>
      ) : <p>{photo.name}</p>}
      <div className="row">
        <button className="primary" onClick={onSimilar}>Find similar</button>
        {!info.demo && <button onClick={() => (sure ? onDelete() : setSure(true))}>{sure ? "Delete for good?" : "Delete"}</button>}
        <button onClick={onClose}>Close</button>
      </div>
    </dialog>
  );
}

function App() {
  const [photos, setPhotos] = useState<Photo[]>([]);
  const [total, setTotal] = useState<number | null>(null);
  const [text, setText] = useState("");
  const [results, setResults] = useState<Results | null>(null);
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const [upload, setUpload] = useState<Upload | null>(null);
  const [open, setOpen] = useState<Photo | null>(null);
  const [over, setOver] = useState(false);
  const [info, setInfo] = useState<Info>({ demo: false, credits: {} });
  const latest = useRef(0); // so a slow search can't replace a newer one
  const uploading = upload !== null && upload.done < upload.total;

  const fail = (e: unknown) => setProblem((e as Error).message);

  async function refresh() {
    try {
      const page = await listPhotos();
      setPhotos(page.photos);
      setTotal(page.total);
    } catch (e) {
      fail(e);
    }
  }
  useEffect(() => {
    void refresh();
    getInfo().then(setInfo, () => {}); // refresh already reports a server that can't be reached
  }, []);

  async function more() {
    setBusy(true);
    try {
      const page = await listPhotos(photos.at(-1)?.id);
      setPhotos((now) => [...now, ...page.photos.filter((p) => !now.some((n) => n.id === p.id))]);
      setTotal(page.total);
    } catch (e) {
      fail(e);
    }
    setBusy(false);
  }

  async function show(title: string, search: Promise<{ photos: Photo[] }>) {
    const mine = ++latest.current;
    setBusy(true);
    setProblem("");
    setOpen(null);
    try {
      const found = await search;
      if (mine !== latest.current) return;
      setResults({ title, photos: found.photos });
      scrollTo({ top: 0 });
    } catch (e) {
      if (mine === latest.current) fail(e);
    }
    if (mine === latest.current) setBusy(false);
  }

  function showAll() {
    latest.current++;
    setBusy(false);
    setResults(null);
    setText("");
  }

  function searchText(event: FormEvent) {
    event.preventDefault();
    const words = text.trim();
    if (words) void show(`Results for “${words}”`, searchWords(words));
  }

  async function add(files: File[]) {
    if (!files.length || uploading || info.demo) return;
    showAll();
    setProblem("");
    const state: Upload = { done: 0, total: files.length, repeats: 0, failed: [] };
    setUpload({ ...state });
    // One at a time: the model uses the whole processor for each photo anyway
    for (const file of files) {
      try {
        const { photo, new: fresh } = await addPhoto(file);
        if (fresh) {
          setPhotos((now) => [photo, ...now]);
          setTotal((n) => (n ?? 0) + 1);
        } else state.repeats++;
      } catch (e) {
        state.failed.push(`${file.name}: ${(e as Error).message}`);
      }
      state.done++;
      setUpload({ ...state, failed: [...state.failed] });
    }
  }

  async function remove(photo: Photo) {
    try {
      await deletePhoto(photo.id);
      setPhotos((now) => now.filter((p) => p.id !== photo.id));
      setResults((now) => now && { ...now, photos: now.photos.filter((p) => p.id !== photo.id) });
      setTotal((n) => (n ?? 1) - 1);
    } catch (e) {
      fail(e);
    }
    setOpen(null);
  }

  // Only a search with words marks which matches are good
  const good = results?.photos.filter((p) => p.good !== false) ?? [];
  const weak = results?.photos.filter((p) => p.good === false) ?? [];

  return (
    <main className={over ? "over" : ""}
      onDragOver={(e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); setOver(true); } }}
      onDragLeave={(e) => !e.currentTarget.contains(e.relatedTarget as Node | null) && setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); void add([...e.dataTransfer.files]); }}>
      <header>
        <h1>Image search</h1>
        {!info.demo && <label className={`button${uploading ? " off" : ""}`}>
          Add photos
          <input id="add" type="file" accept={TYPES} multiple disabled={uploading}
            onChange={(e) => { const files = [...(e.target.files ?? [])]; e.target.value = ""; void add(files); }} />
        </label>}
      </header>

      <form onSubmit={searchText} role="search">
        <input type="search" aria-label="Describe a photo" placeholder="Describe a photo, like “a dog on a beach”" maxLength={300}
          value={text} onChange={(e) => setText(e.target.value)} />
        <button className="primary">Search</button>
        <label className="button">
          Search with a photo
          <input id="by-photo" type="file" accept={TYPES}
            onChange={(e) => { const file = e.target.files?.[0]; e.target.value = ""; if (file) void show(`Photos like ${file.name}`, searchPhoto(file)); }} />
        </label>
      </form>

      {info.demo && <p className="bar">This demo has a fixed set of photos. A photo you search with is not kept.</p>}
      {problem && <p className="bar bad" role="alert">{problem}</p>}
      {upload && (
        <div className="bar" role="status">
          {uploading ? (
            <><label htmlFor="progress">Adding {upload.done + 1} of {upload.total}</label> <progress id="progress" value={upload.done} max={upload.total} /></>
          ) : (
            <>
              {count(upload.total - upload.repeats - upload.failed.length)} added.
              {upload.repeats > 0 && ` ${count(upload.repeats)} already here.`}{" "}
              <button onClick={() => setUpload(null)}>Close</button>
            </>
          )}
          {upload.failed.length > 0 && <ul className="failed">{upload.failed.map((f, i) => <li key={i}>{f}</li>)}</ul>}
        </div>
      )}

      {results ? (
        <section aria-busy={busy}>
          <div className="title"><h2>{results.title}</h2><button onClick={showAll}>Show all photos</button></div>
          {good.length > 0 ? <Grid photos={good} onOpen={setOpen} /> : <p>{total ? "Nothing matches well." : "Add some photos first, then search them."}</p>}
          {weak.length > 0 && <><h3>Less likely</h3><Grid photos={weak} onOpen={setOpen} /></>}
        </section>
      ) : (
        <section aria-busy={busy}>
          {total === 0 && !uploading && (
            <div className="empty">
              <h2>Add photos to get started</h2>
              <p>Drop them here or use the button above. They stay on this computer.</p>
            </div>
          )}
          {!!total && <><h2>{count(total)}</h2><Grid photos={photos} onOpen={setOpen} /></>}
          {total !== null && photos.length < total && <button className="more" onClick={more} disabled={busy}>Show more</button>}
        </section>
      )}

      {open && (
        <Viewer key={open.id} photo={open} info={info} onClose={() => setOpen(null)} onDelete={() => void remove(open)}
          onSimilar={() => void show(info.demo ? "Similar photos" : `Photos like ${open.name}`, similarTo(open.id))} />
      )}
    </main>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
