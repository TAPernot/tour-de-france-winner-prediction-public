"""A tiny made-up world (3 Tours, 4 riders) with every table the feature builder reads.

It contains deliberate traps for leakage: a race that ends after the 2024 Tour
starts, a stage win on the Tour's first day, and a race older than 365 days.
Expected values are worked out by hand in test_features.py.
"""
import pandas as pd


def _d(s):
    return pd.Timestamp(s) if s else pd.NaT


def feature_world() -> dict[str, pd.DataFrame]:
    race = lambda rid, slug, y, cat, s, e, tour=False: dict(  # noqa: E731
        race_id=rid, race_slug=slug, year=y, race_category=cat, start_date=_d(s), end_date=_d(e),
        is_target_race=tour, results_coverage="full" if tour or cat == "grand-tour" else "top10")
    races = pd.DataFrame([
        race("tour-de-france_2022", "tour-de-france", 2022, "tour", "2022-07-01", "2022-07-24", True),
        race("tour-de-france_2023", "tour-de-france", 2023, "tour", "2023-07-01", "2023-07-23", True),
        race("tour-de-france_2024", "tour-de-france", 2024, "tour", "2024-06-29", "2024-07-21", True),
        race("giro-d-italia_2023", "giro-d-italia", 2023, "grand-tour", "2023-05-06", "2023-05-28"),   # 399 days before: too old
        race("giro-d-italia_2024", "giro-d-italia", 2024, "grand-tour", "2024-05-04", "2024-05-26"),
        race("vuelta-a-espana_2023", "vuelta-a-espana", 2023, "grand-tour", "2023-08-26", "2023-09-17"),
        race("vuelta-a-espana_2024", "vuelta-a-espana", 2024, "grand-tour", "2024-08-17", "2024-09-08"),  # after the Tour starts
        race("dauphine_2024", "dauphine", 2024, "week-race", "2024-06-02", "2024-06-09"),
        race("milan-san-remo_2024", "milan-san-remo", 2024, "monument", "2024-03-16", "2024-03-16"),
    ])
    riders = pd.DataFrame([
        dict(rider_id="A", rider_name="Ana", birthdate=_d("1998-09-21"), height_m=1.76, weight_kg=66.0),
        dict(rider_id="B", rider_name="Bo", birthdate=_d("1990-01-01"), height_m=1.80, weight_kg=70.0),
        dict(rider_id="C", rider_name="Cy", birthdate=pd.NaT, height_m=None, weight_kg=None),
        dict(rider_id="D", rider_name="Di", birthdate=_d("2001-05-05"), height_m=1.70, weight_kg=60.0),
    ])
    team = {"A": "X", "D": "X", "B": "Y", "C": "Y"}
    sl = []
    for rid, y, riders_in in (("tour-de-france_2022", 2022, "ABC"), ("tour-de-france_2023", 2023, "ABC"),
                              ("tour-de-france_2024", 2024, "ABCD")):
        for i, r in enumerate(riders_in, 1):
            sl.append(dict(race_id=rid, year=y, rider_id=r, rider_name=r, team_name=team[r],
                           bib_number=10 * i + 1 if r in "AB" else 10 * i + 2,
                           is_team_leader_bib=r in "AB", age=30))
    startlists = pd.DataFrame(sl)
    # outcomes: (race, rider) -> (gc_rank, finished)
    out = {("tour-de-france_2022", "A"): (1, 1), ("tour-de-france_2022", "B"): (5, 1), ("tour-de-france_2022", "C"): (None, 0),
           ("tour-de-france_2023", "A"): (2, 1), ("tour-de-france_2023", "B"): (1, 1), ("tour-de-france_2023", "C"): (20, 1),
           ("tour-de-france_2024", "A"): (1, 1), ("tour-de-france_2024", "B"): (3, 1), ("tour-de-france_2024", "C"): (None, 0),
           ("tour-de-france_2024", "D"): (10, 1)}
    tp = []
    for (rid, r), (rank, fin) in out.items():
        y = int(rid[-4:])
        tp.append(dict(race_id=rid, year=y, rider_id=r, gc_rank=rank, status="finished" if fin else "DNF",
                       left_on_stage=None, gc_gap_s=0.0 if rank == 1 else (100.0 * rank if rank else None),
                       gc_available=1, finished=fin, is_winner=int(rank == 1), is_top3=int(bool(rank) and rank <= 3),
                       is_top10=int(bool(rank) and rank <= 10), title_annulled=0))
    tour_participation = pd.DataFrame(tp)
    rr = lambda rid, y, r, rank, st="finished", gap=None: dict(  # noqa: E731
        race_id=rid, race_slug=rid.rsplit("_", 1)[0], year=y, rank=rank, status=st, rider_id=r, rider_name=r, gap_s=gap)
    results = pd.DataFrame(
        [rr(rid, int(rid[-4:]), r, rank, "finished" if fin else "DNF") for (rid, r), (rank, fin) in out.items()] + [
            rr("giro-d-italia_2024", 2024, "A", 2, gap=45.0), rr("giro-d-italia_2024", 2024, "B", None, "DNF"),
            rr("giro-d-italia_2023", 2023, "A", 1),                       # too old
            rr("vuelta-a-espana_2023", 2023, "B", 3, gap=100.0),
            rr("vuelta-a-espana_2024", 2024, "A", 1),                     # after the start
            rr("dauphine_2024", 2024, "A", 1, gap=0.0), rr("dauphine_2024", 2024, "B", 4, gap=30.0),
            rr("milan-san-remo_2024", 2024, "B", 2)])
    sw = lambda sid, rid, slug, date, typ, r: dict(  # noqa: E731
        stage_id=sid, race_id=rid, race_slug=slug, year=int(rid[-4:]), date=_d(date), stage_label=sid[-1],
        stage_type=typ, rider_id=r, rider_name=r)
    stage_wins = pd.DataFrame([
        sw("dauphine_2024_stage-3", "dauphine_2024", "dauphine", "2024-06-05", "mountain", "A"),
        sw("giro-d-italia_2024_stage-5", "giro-d-italia_2024", "giro-d-italia", "2024-05-08", "individual_time_trial", "A"),
        sw("tour-de-france_2024_stage-1", "tour-de-france_2024", "tour-de-france", "2024-06-29", "flat", "A"),  # on the start day
        sw("giro-d-italia_2023_stage-9", "giro-d-italia_2023", "giro-d-italia", "2023-05-14", "mountain", "B")])  # too old
    st = lambda n, typ, km: dict(stage_id=f"tour-de-france_2024_stage-{n}", race_id="tour-de-france_2024",  # noqa: E731
                                 year=2024, stage_label=str(n), date=_d("2024-06-29"), distance_km=km,
                                 stage_type=typ, stage_winner="x")
    stages = pd.DataFrame([st(1, "flat", 100.0), st(2, "mountain", 150.0), st(3, "individual_time_trial", 30.0),
                           st(4, "mountain", 120.0)])
    stage_weather = pd.DataFrame([
        dict(stage_id=s, clim_t_max_c=tmax, clim_precip_mm_day=2.0, clim_wind_max_kmh=wind, act_t_max_c=20.0)
        for s, tmax, wind in (("tour-de-france_2024_stage-1", 31.0, 30.0), ("tour-de-france_2024_stage-2", 29.0, 10.0),
                              ("tour-de-france_2024_stage-3", 33.0, 10.0), ("tour-de-france_2024_stage-4", 25.0, 10.0))])
    uci = pd.DataFrame([dict(year=2023, rank=3, rider_id="A", points=300.0)])
    return {"races": races, "riders": riders, "stages": stages, "stage_weather": stage_weather,
            "startlists": startlists, "results": results, "tour_participation": tour_participation,
            "stage_wins": stage_wins, "uci_rankings_official": uci}
