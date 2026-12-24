"""Collect Falcon 9 launch and landing data from Launch Library 2."""

import json
from pathlib import Path

import pandas as pd
import requests


class LaunchLibraryCollector:
    """Downloads Falcon 9 launches and turns them into a table.

    Each downloaded page is saved on disk, because the free API allows
    only about 15 requests per hour.
    """

    BASE_URL = "https://ll.thespacedevs.com/2.3.0/launches/previous/"

    def __init__(self, cache_dir: str = "data/raw"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.headers = {"User-Agent": "falcon-landing-predictor (student project)"}

    def fetch_launches(self) -> list:
        """Return all Falcon 9 launches, using saved pages when available."""
        launches = []
        url = self.BASE_URL + "?search=Falcon%209&mode=detailed&ordering=net&limit=100"
        page_number = 1

        while url:
            page = self._get_page(url, page_number)
            if page is None:
                break
            launches.extend(page["results"])
            print(f"Page {page_number}: {len(launches)} of {page['count']} launches")
            url = page["next"]
            page_number += 1

        return launches

    def _get_page(self, url: str, page_number: int):
        """Read one page from disk, or download it and save it."""
        cache_file = self.cache_dir / f"page_{page_number:02d}.json"
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        response = requests.get(url, headers=self.headers, timeout=120)
        if response.status_code == 429:
            print("Rate limit reached. Run the script again in one hour.")
            return None
        response.raise_for_status()

        page = response.json()
        cache_file.write_text(json.dumps(page), encoding="utf-8")
        return page

    @staticmethod
    def parse_launch(launch: dict):
        """Turn one launch into one flat row. Returns None if not a Falcon 9."""
        rocket = launch.get("rocket") or {}
        configuration = rocket.get("configuration") or {}
        if configuration.get("name") != "Falcon 9":
            return None

        stages = rocket.get("launcher_stage") or []
        stage = stages[0] if stages else {}
        booster = stage.get("launcher") or {}
        landing = stage.get("landing") or {}
        zone = landing.get("landing_location") or {}
        landing_type = landing.get("type") or {}

        mission = launch.get("mission") or {}
        orbit = mission.get("orbit") or {}
        pad = launch.get("pad") or {}
        location = pad.get("location") or {}

        return {
            "launch_id": launch.get("id"),
            "name": launch.get("name"),
            "date": launch.get("net"),
            "launch_status": (launch.get("status") or {}).get("name"),
            "orbit": orbit.get("abbrev"),
            "pad": pad.get("name"),
            "site": location.get("name"),
            "latitude": pad.get("latitude"),
            "longitude": pad.get("longitude"),
            "booster": booster.get("serial_number"),
            "booster_flight_number": stage.get("launcher_flight_number"),
            "reused": stage.get("reused"),
            "landing_attempt": landing.get("attempt"),
            "landing_success": landing.get("success"),
            "landing_zone": zone.get("abbrev"),
            "landing_type": landing_type.get("abbrev"),
        }

    def build_dataset(self) -> pd.DataFrame:
        """Download, parse and collect everything into one DataFrame."""
        rows = [self.parse_launch(launch) for launch in self.fetch_launches()]
        return pd.DataFrame([row for row in rows if row is not None])


if __name__ == "__main__":
    collector = LaunchLibraryCollector()
    df = collector.build_dataset()

    if df.empty:
        print("No data collected.")
    else:
        df.to_csv("data/falcon9_launches.csv", index=False)
        print(f"\nSaved {len(df)} launches to data/falcon9_launches.csv")
        print(df.tail())