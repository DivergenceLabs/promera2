# Diversity selection

The selector uses boundary-aware CDR preclustering at normalized Levenshtein
distance 0.4, pair-ranked swaps and no CDR-max by default. Search results are
local heuristics, not proofs of global optimality. Metric and builder definitions
are recorded in frontier output metadata.

Pose features read a record's `scores` key, else its `heroes` key.
Record preparation and selection never run models or modify candidate records.
Surface annotations are supplied by the caller in full-target input numbering.
