# Measure list (`dfo_apis.search.retrieval.measure_list`)

The measure list lets search find a measure by what a phrase means, after its own recall finds none. It is one directory of prebuilt files: measure names, everyday phrases, the variables of each measure, vectors and a sentence model. `src/dfo_apis/search/retrieval/measure_list/catalogue.py` describes the files, and `build.write_measure_list` writes them. Search uses a list only when `SEARCH_MEASURE_LIST_DIR` is set.

## Where the files live

The image carries the list at `/app/measure-list/`, because Cloud Run keeps files a process writes in memory. The files are read through memory maps, so the system can release their pages.

`deploy.yml` copies the directory that `vars.MEASURE_LIST_URI` names, such as `gs://<bucket>/<version>/`, and passes it to the build as the named context `measure-list`. The variable belongs to the GitHub Environment, and the deploy's service account needs `roles/storage.objectViewer` on the bucket. With the variable unset, `/app/measure-list/` is empty.

A local build takes a list the same way:

```bash
docker build --build-context measure-list=<directory> .
```

## Turn it on

1. Upload the list to a new directory of the bucket. Do not overwrite a directory a deployed image was built from.
1. Set `vars.MEASURE_LIST_URI` in the GitHub Environment to that directory.
1. Deploy. A changed variable starts no deploy by itself, so dispatch the workflow when no commit is waiting.
1. Set `SEARCH_MEASURE_LIST_DIR=/app/measure-list` on `SERVICE_APIS`, in the infrastructure repository.

The service fails at start-up when the setting is set and the directory holds no complete list. Unset the setting before deploying an image built without one.

## Turn it off

Unset `SEARCH_MEASURE_LIST_DIR` on `SERVICE_APIS`. The files stay in the image, unread.
