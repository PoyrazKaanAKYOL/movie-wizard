// =====================================================================
// Movie Wizard - Power Query (M) scripts
// 1) Home > Transform data > New Source > Blank Query, rename it DataFolder,
//    open Advanced Editor and paste ONLY:   "C:\movie-wizard\powerbi\data\"
//    (change the path to where you saved the folder; keep the last backslash)
// 2) For each table below: New Source > Blank Query > Advanced Editor,
//    paste the block, and rename the query to the name in the header.
// Culture "en-US" makes sure "4.0" is read as four, also on a Turkish PC.
// =====================================================================

// ---------------- fact_ratings
let
    Source = Csv.Document(File.Contents(DataFolder & "fact_ratings.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {
        {"userId", Int64.Type}, {"movieId", Int64.Type}, {"rating", type number},
        {"liked", Int64.Type}, {"rating_date", type date}, {"rating_year", Int64.Type}, {"split", type text}}, "en-US")
in
    Typed

// ---------------- dim_movies
let
    Source = Csv.Document(File.Contents(DataFolder & "dim_movies.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {
        {"movieId", Int64.Type}, {"title", type text}, {"clean_title", type text}, {"year", Int64.Type},
        {"decade", Int64.Type}, {"genres", type text}, {"n_genres", Int64.Type}, {"n_ratings", Int64.Type},
        {"mean_rating", type number}, {"imdbId", Int64.Type}, {"tmdbId", Int64.Type},
        {"decade_label", type text}, {"popularity_band", type text}, {"popularity_order", Int64.Type}, {"imdb_url", type text}}, "en-US")
in
    Typed

// ---------------- dim_users
let
    Source = Csv.Document(File.Contents(DataFolder & "dim_users.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {
        {"userId", Int64.Type}, {"n_ratings", Int64.Type}, {"mean_rating", type number},
        {"first_rating", type date}, {"last_rating", type date}, {"activity_band", type text}}, "en-US")
in
    Typed

// ---------------- bridge_movie_genre
let
    Source = Csv.Document(File.Contents(DataFolder & "bridge_movie_genre.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {{"movieId", Int64.Type}, {"genre", type text}}, "en-US")
in
    Typed

// ---------------- dim_genre
let
    Source = Csv.Document(File.Contents(DataFolder & "dim_genre.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {{"genre", type text}}, "en-US")
in
    Typed

// ---------------- movie_tags
let
    Source = Csv.Document(File.Contents(DataFolder & "movie_tags.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {{"userId", Int64.Type}, {"movieId", Int64.Type}, {"tag", type text}}, "en-US")
in
    Typed

// ---------------- model_metrics
let
    Source = Csv.Document(File.Contents(DataFolder & "model_metrics.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {
        {"experiment", type text}, {"system", type text}, {"metric", type text},
        {"value", type number}, {"system_order", Int64.Type}}, "en-US")
in
    Typed

// ---------------- demo_recommendations
let
    Source = Csv.Document(File.Contents(DataFolder & "demo_recommendations.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {
        {"request", type text}, {"rank", Int64.Type}, {"title", type text}, {"genres", type text},
        {"taste", type number}, {"request_match", type number}, {"final_score", type number}, {"constraints", type text}}, "en-US")
in
    Typed

// ---------------- parser_test
let
    Source = Csv.Document(File.Contents(DataFolder & "parser_test.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {
        {"set", type text}, {"request", type text}, {"genres_in", Int64.Type}, {"genres_out", Int64.Type},
        {"period", Int64.Type}, {"all_correct", Int64.Type}, {"parsed", type text}}, "en-US")
in
    Typed
