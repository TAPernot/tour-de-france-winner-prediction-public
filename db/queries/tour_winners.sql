-- Every Tour winner with the pre-race facts the model will see.
-- Shows how often the winner was already the favourite on UCI-style points.
SELECT year,
       rider_name,
       age_at_start,
       points_12m,
       points_rank_in_field,
       title_annulled
FROM v_tour_starters
WHERE is_winner = 1
ORDER BY year;
