# Privacy policy — PubMed Appraiser extension

_Last updated: 10 December 2026 (shared server added)_

PubMed Appraiser is a free, open-source browser extension. It shows on PubMed whether a study has enough
evidence to back its own conclusion. It collects no personal information.

## What the extension sends, and where

- **Only PubMed IDs.** When you open an article or a search on `pubmed.ncbi.nlm.nih.gov`, the extension
  sends the PubMed IDs (PMIDs) of the papers on that page to the appraiser server, and nothing else. No
  page content, search terms, browsing history, cookies or identifiers about you are sent.
- **To the appraiser server.** By default that is the project's shared server on Google Cloud Run
  (`pubmed-appraiser-909463295457.us-central1.run.app`), run by the extension's author. You can switch
  to a server on your own computer (`http://127.0.0.1:8765`), in which case nothing leaves your machine
  except that server's own requests to the public sources below, or to any other server you choose.
  Whichever server you use can see the PMIDs and your IP address, as with any website.
- **Public sources.** The server fetches the papers from free public services: PubMed and PubMed Central
  (US National Library of Medicine), NIH iCite and ClinicalTrials.gov. It sends them only paper and trial
  identifiers.

## What is stored

- **In your browser:** the server address you chose (Chrome sync storage) and verdicts for papers you
  viewed, which are deleted after a week (local storage). Removing the extension deletes both.
- **On the server:** a cache of the public records it fetched, to answer faster and reduce load on NCBI.
  Like any web server, it writes a standard access log (IP address, time, the PMIDs requested), kept by
  its host for troubleshooting and not shared or used for anything else.

## What the extension does not do

- No analytics, tracking, advertising or third-party scripts.
- No selling or transferring of data, and no use of data for anything except showing verdicts.
- It runs only on `pubmed.ncbi.nlm.nih.gov`.

## Contact

Questions or concerns: open an issue at
<https://github.com/victoria-lpt/pubmed-appraiser/issues>.
