"""Step 1: download the public data.

    python -m kyc_assistant.pipeline.step1_download

Outputs:
- data/sanctions/un_consolidated.xml: UN Security Council consolidated list (scsanctions.un.org)
- data/midv2020/<source>/: MIDV-2020 annotations and the selected images (FTP, about 6 GB streamed
  for 270 images kept; 30 min to 2 h depending on the server)
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from kyc_assistant.config import get_paths, load_config, setup_logging
from kyc_assistant.datasets import midv2020
from kyc_assistant.rules.screening import download as download_list
from kyc_assistant.rules.screening import load_list

log = logging.getLogger(__name__)


def main(cfg: dict) -> None:
    paths = get_paths(cfg)
    target = download_list(cfg["sanctions"]["url"], paths["sanctions"] / "un_consolidated.xml")
    log.info("UN consolidated list: %d individuals", len(load_list(target)))

    m = cfg["midv"]

    def fetch(source: str) -> None:
        log.info("MIDV-2020 %s: streaming the archive", source)
        n = midv2020.download(source, m["doc_types"], m["indices"], paths["midv"])
        log.info("MIDV-2020 %s: %d new images", source, n)

    with ThreadPoolExecutor(len(m["sources"])) as pool:  # one FTP connection per archive
        list(pool.map(fetch, m["sources"]))


if __name__ == "__main__":
    setup_logging()
    main(load_config())
