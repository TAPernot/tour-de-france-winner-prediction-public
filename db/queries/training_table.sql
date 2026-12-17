-- A first modelling table: one row per starter, pre-race features + target.
-- Every feature uses only information dated before the Tour's start.
WITH prev AS (
    SELECT cur.race_id, cur.rider_id,
           COUNT(p.race_id)   AS previous_tours,
           MIN(p.gc_rank)     AS best_previous_rank,
           SUM(COALESCE(p.is_top3, 0)) AS previous_podiums
    FROM tour_participation cur
    LEFT JOIN tour_participation p
           ON p.rider_id = cur.rider_id AND p.year < cur.year AND p.title_annulled = 0
    GROUP BY cur.race_id, cur.rider_id
)
SELECT s.race_id, s.year, s.rider_id, s.rider_name,
       s.age_at_start, s.height_m, s.weight_kg, s.is_team_leader_bib,
       s.points_12m, s.points_rank_in_field, s.points_stage_races_12m, s.points_stage_wins_12m,
       s.uci_rank_prev_season, s.uci_table_published,
       prev.previous_tours, prev.best_previous_rank, prev.previous_podiums,
       rt.n_mountain_stages, rt.itt_km, rt.n_hot_stages,
       s.is_winner, s.is_top3, s.is_top10
FROM v_tour_starters s
JOIN prev        ON prev.race_id = s.race_id AND prev.rider_id = s.rider_id
JOIN v_tour_route rt ON rt.race_id = s.race_id
WHERE s.gc_available = 1 AND s.title_annulled = 0
ORDER BY s.year, s.points_rank_in_field;
