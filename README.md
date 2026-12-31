# Showing Planner

Showing Planner is a local web app for real estate agents. It ranks homes against what a client
asked for, rates their condition from listing photos, and plans the driving route for a day of
showings.

![Tier list of demo homes with the reasons for each score](docs/images/showing-planner-demo.png)

Agents get listings as spreadsheets with different columns, photos in folders, and showing times
that only work at certain hours. This app takes those files as they are, so it needs no MLS feed. I
am a licensed agent and built it around that work.

## Run it

You need Python 3.12. In PowerShell, from the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Press **Try it with demo listings** to load 60 made-up homes. The install is about 1 GB because it
includes PyTorch, and photo scoring downloads a 600 MB model the first time. No API key is needed.
For road drive times, copy `.env.example` to `.env` and add a free OpenRouteService key.

Run the tests with `.\.venv\Scripts\python.exe -m pytest`.

## How it works

### Ranking

Must-haves such as the budget remove a home and say why. Every other home gets a score
from 0 to 1 on price, size, commute, condition and the other things the client cares about. The
client's weights combine those into one number, which sets the tier from S to D. If more than half
of the weight has no data, the home gets no tier.

### Photos

OpenCLIP, a pretrained model, turns each photo into 512 numbers. A small scikit-learn
model learns from those numbers and the agent's own 1 to 5 ratings. About 1 home in 5 is kept out of
training, with all its photos, to test the result. Before there are enough ratings, OpenCLIP compares
photos with written descriptions instead. Photos match to homes by MLS number or address in the file
or folder name.

### Route

OR-Tools solves a vehicle routing problem with time windows: one car and many stops, each
open only at certain times. It visits as many homes as it can first and only then shortens the
drive. Without that order, the shortest route would be to skip homes. Skipped homes show the reason.

![A planned day with arrival times for each home](docs/images/plan-a-day.png)

Data is stored in SQLite on the agent's computer.

## Results

I compared the planner with always driving to the nearest open home, over 200 simulated days
(`python -m benchmarks.routing`).

| | Planner | Nearest open home |
|---|---|---|
| Homes missed, out of 1,317 | 130 | 283 |
| Driving time, on the 29 days when both reached every home | 8.4% less | |

These are straight-line estimates on made-up schedules, and I have not measured real roads yet. The
solver stops after 0.2 seconds per day, so a slower computer can miss a few more homes.

Before any training, the photo model named the room correctly in 26 of 28 test photos and set aside
all 15 floor plans, maps and logos. Those were hand-picked free images, many of them old interiors
and none of them bathrooms, so expect less on real listings. How well it rates condition is unknown,
because there are not enough rated photos yet.

## Limits

- Rankings leave out demographics, schools, crime and neighborhood quality, to stay clear of steering
  under fair housing law.
- Condition scores cover what is visible in photos. They are not an appraisal or inspection.
- The app does not scrape listing sites. Check with your broker before loading MLS data or photos.
- Listings and photos are stored in `data/`, which Git ignores. Looking up an address sends it to the
  US Census geocoder, or to OpenStreetMap if you turn that on. A planned route loads its map pictures
  from OpenStreetMap, which shows them the area but not the addresses. Drive times, listing search, Google
  Maps links and the 3D view send what they need to those services when you use them.

Drive times © openrouteservice by HeiGIT, map data from OpenStreetMap.
