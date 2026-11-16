# CS445-Final-Project---NFL-
Final project for CS445. Does predictable NFL play calling hurt offensive EPA?

## Data
From nflverse (https://github.com/nflverse/nflverse-data/releases)
- Play-by-play, 1999-2025: 27 parquet files, 1,279,628 plays, 372 columns
- Participation, 2016-2025: 10 parquet files, 478,989 plays (formation, personnel, defenders in box)

## Running
Run these from the repo folder on atlanta with the cluster up.

```
bash scripts/get_data.sh
unset PYTHONPATH
spark-submit --master spark://atlanta.cs.colostate.edu:30136 src/clean_pbp.py /nfl/pbp /nfl/clean 2>/dev/null
spark-submit --master spark://atlanta.cs.colostate.edu:30136 src/join_participation.py /nfl/clean /nfl/participation /nfl/clean_part 2>/dev/null
```

`clean_pbp.py` keeps run and pass plays and drops penalties that wiped out the play, special teams, kneels, spikes,
two point tries, aborted snaps, plays missing down/distance/yardline/EPA, and duplicates. Output is /nfl/clean
(903,663 plays, split by season).

`is_pass` is the called play, so it's 1 for any QB dropback. That includes sacks and scrambles, even though the data
lists scrambles as play_type run. `is_scramble` is there if we want to rerun things without scrambles.

`join_participation.py` adds formation, number of RB/TE/WR, defenders in the box, and number of DBs to the 2016-2025
plays. Formation names changed in 2023 so they're grouped into shotgun, under_center, pistol, and other. Only pre-snap
columns are used (no pass rushers, pressure, routes, or coverage). Output is /nfl/clean_part (342,498 plays).
