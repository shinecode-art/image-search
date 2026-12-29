# Image search

Find your photos by describing what is in them. No tags or file names needed.

![Results for the search: a boat on the water](screenshot.png)

- **Search with words**, such as "a dog on a beach", in English, Malay and other languages.
- **Search with a photo**, or find photos similar to one you have.
- **Private.** The AI model runs on your own computer, so photos never leave it. No API key and no cost.

Built with Python, PyTorch, FastAPI and React.

## How it works

1. The model, Google's [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) (Apache 2.0), turns each photo into a list of 768 numbers that describe its content.
2. It turns your words into the same kind of list. The closer two lists are, the better the match.
3. The app compares your search with every photo and shows the best 24. Weak matches go under "Less likely".

Photos are kept in the `data` folder, with their details and numbers in SQLite.

## How accurate it is

Measured on 300 random photos from the public [Crossmodal-3600](https://google.github.io/crossmodal-3600/) set, by searching for each photo with a caption a person wrote:

| Language | Right photo first | In the top 5 | In the top 24 |
|---|---|---|---|
| English | 81% | 98% | 100% |
| Indonesian | 86% | 98% | 100% |
| Chinese | 67% | 91% | 98% |
| Hindi | 27% | 48% | 78% |

The set has no Malay. Indonesian is close to it, and a few Malay searches tried by hand worked. A larger library makes the first place harder to get.

Adding a photo took about 0.2 seconds on a 6-core desktop processor without a graphics card.

To measure it yourself, download the two files from the link above and run `python evaluate.py captions.zip images.tgz 300` in `backend`.

## Run it

You need [uv](https://docs.astral.sh/uv/) and Node.js 24 or newer.

```
cd frontend
npm install
npm run build
cd ../backend
uv run uvicorn app.main:real_app --factory --port 8200
```

Open http://127.0.0.1:8200. The first start downloads the model (1.5 GB). If the download stays at zero, set `HF_HUB_DISABLE_XET=1` and try again.

To work on the page, also run `npm run dev` in `frontend` and open http://127.0.0.1:5173.

## Test it

```
cd backend
uv run pytest
```

The tests use a small stand-in for the model, so they take seconds.

## Limits

- JPEG, PNG and WebP photos, up to 30 MB and 60 megapixels. iPhone HEIC photos need converting first.
- There is no login. It is made to run on your own computer, so add a login before putting it online.
- To use another address, list it in the `ALLOWED_HOSTS` setting.

## Demo photos

The 160 photos in `demo` are by photographers on Flickr, resized, and shared under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). `demo/credits.json` names each photographer and links to the original, and the app shows this under each photo.

## How it was made

I built this with the help of AI coding assistants.
