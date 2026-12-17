-- Feature: each starter's record in EARLIER Tours (lagged, so no leakage).
-- previous_tours, best_previous_rank, previous_podiums, previous_abandons.
SELECT cur.race_id,
       cur.year,
       cur.rider_id,
       cur.rider_name,
       COUNT(prev.race_id)                                         AS previous_tours,
       MIN(prev.gc_rank)                                           AS best_previous_rank,
       SUM(COALESCE(prev.is_top3, 0))                              AS previous_podiums,
       SUM(CASE WHEN prev.finished = 0 THEN 1 ELSE 0 END)          AS previous_abandons,
       MAX(CASE WHEN prev.year = cur.year - 1 THEN prev.gc_rank END) AS last_year_rank
FROM tour_participation cur
LEFT JOIN tour_participation prev
       ON prev.rider_id = cur.rider_id
      AND prev.year < cur.year
      AND prev.title_annulled = 0
GROUP BY cur.race_id, cur.rider_id
ORDER BY cur.year, best_previous_rank IS NULL, best_previous_rank;
