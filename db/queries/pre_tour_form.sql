-- Feature: results in races that FINISHED in the 365 days BEFORE the Tour started.
-- Best Giro rank, best week-race rank and podiums, Grand Tour abandons.
SELECT t.race_id,
       t.year,
       t.rider_id,
       t.rider_name,
       MIN(CASE WHEN f.race_slug = 'giro-d-italia' THEN f.rank END)                  AS giro_rank,
       MIN(CASE WHEN f.race_category = 'week-race' THEN f.rank END)                  AS best_week_race_rank,
       COALESCE(SUM(f.race_category = 'week-race' AND f.rank <= 3), 0)               AS week_race_podiums,
       COALESCE(SUM(f.race_category IN ('tour', 'grand-tour')
                    AND f.status IN ('DNF', 'DNS', 'OTL')), 0)                       AS gt_abandons_12m
FROM v_tour_starters t
LEFT JOIN (
    SELECT r.rider_id, r.race_slug, r.rank, r.status, ra.race_category, ra.end_date
    FROM results r
    JOIN races ra ON ra.race_id = r.race_id
) f ON f.rider_id = t.rider_id
   AND f.end_date <  t.tour_start
   AND f.end_date >= date(t.tour_start, '-365 days')
GROUP BY t.race_id, t.rider_id
ORDER BY t.year, giro_rank IS NULL, giro_rank;
