knitr::opts_chunk$set(echo = FALSE, warning = FALSE, message = FALSE,
                      fig.align = "center")

# ── Install and load required packages ────────────────────────────────────
pkgs <- c("tidyverse", "lubridate", "caret", "gbm", "ranger",
          "scales", "ggrepel", "gridExtra", "knitr")
for (p in pkgs) {
  if (!require(p, character.only = TRUE))
    install.packages(p, repos = "http://cran.us.r-project.org")
}

library(tidyverse)
library(lubridate)
library(caret)
library(gbm)
library(ranger)
library(scales)
library(ggrepel)
library(gridExtra)
library(knitr)

# Helper functions
rmse <- function(actual, predicted) sqrt(mean((actual - predicted)^2))
rsq  <- function(actual, predicted) cor(actual, predicted)^2

# ── Load dataset ───────────────────────────────────────────────────────────
# Place metacritic_games.csv in the same folder as this Rmd before knitting.
# Dataset: https://www.kaggle.com/datasets/skateddu/metacritic-games-stats-20112019

games_raw <- read_csv("metacritic_games.csv", show_col_types = FALSE)

# ── Data cleaning and feature engineering ─────────────────────────────────
games <- games_raw %>%
  select(-number_players) %>%
  mutate(
    release_date       = mdy(release_date),
    release_year       = year(release_date),
    release_month      = month(release_date),
    is_holiday_release = release_month %in% c(11, 12),
    developer          = replace_na(developer, "Unknown"),
    genre              = replace_na(genre, "Miscellaneous"),
    rating             = replace_na(rating, "Unknown"),
    rating             = if_else(rating %in% c("RP", "AO"), "Unknown", rating),
    total_user_reviews = positive_users + neutral_users + negative_users,
    user_positive_ratio = if_else(
      total_user_reviews > 0, positive_users / total_user_reviews, NA_real_
    )
  )

# Top developer flag: studios with >= 5 games and mean Metascore >= 80
# Computed from training data only to avoid look-ahead bias
top_devs <- games %>%
  filter(release_year <= 2017) %>%
  group_by(developer) %>%
  summarise(n = n(), mean_meta = mean(metascore), .groups = "drop") %>%
  filter(n >= 5, mean_meta >= 80) %>%
  pull(developer)

games <- games %>%
  mutate(is_top_developer = developer %in% top_devs)

# Temporal train/test split: train = 2011-2017, test = 2018-2019
train_raw <- games %>% filter(release_year <= 2017)
test_raw  <- games %>% filter(release_year >= 2018)

# Prepare model-ready data
TOP_PLATFORMS  <- c("PC", "PS4", "XONE", "Switch", "3DS", "VITA", "WIIU")
MODEL_FEATURES <- c("user_score", "total_user_reviews", "user_positive_ratio",
                    "platform", "genre", "rating", "release_year",
                    "release_month", "is_holiday_release", "is_top_developer")
TARGET         <- "metascore"
genre_lvls     <- sort(unique(train_raw$genre))
rating_lvls    <- c("E", "E10+", "T", "M", "Unknown")

prep_df <- function(df) {
  df %>%
    mutate(
      platform = factor(
        if_else(platform %in% TOP_PLATFORMS, platform, "Other"),
        levels = c(TOP_PLATFORMS, "Other")
      ),
      genre  = factor(genre,  levels = genre_lvls),
      rating = factor(rating, levels = rating_lvls)
    ) %>%
    select(all_of(c(MODEL_FEATURES, TARGET))) %>%
    drop_na()
}

train_df <- prep_df(train_raw)
test_df  <- prep_df(test_raw)

# 3-fold cross-validation control
fit_ctrl <- trainControl(method = "cv", number = 3, verboseIter = FALSE)

# Initialise results table
model_results <- tibble(Model = character(), `CV RMSE` = numeric(),
                        `CV R2` = numeric(), `Test RMSE` = numeric(),
                        `Test R2` = numeric())

tibble(
  Variable  = c("game", "platform", "developer", "genre", "rating",
                "release_date", "positive/neutral/negative_users",
                "user_score", "metascore"),
  Type      = c("Character", "Categorical", "Character", "Categorical",
                "Categorical", "Date", "Integer", "Integer", "Integer"),
  Notes     = c("Game title", "PC, PS4, XONE, Switch, etc.",
                "Development studio", "Action, RPG, Sports, etc.",
                "ESRB rating (E, E10+, T, M)",
                "Release date", "Audience review counts (used as features)",
                "Audience aggregate score — predictor",
                "Critic aggregate score — TARGET")
) %>%
  kable(caption = "Dataset variables.", booktabs = TRUE)

ggplot(games, aes(x = metascore)) +
  geom_histogram(binwidth = 3, fill = "#3E7CB1",
                 colour = "white", alpha = 0.85) +
  geom_vline(xintercept = mean(games$metascore),
             colour = "red", linetype = "dashed", linewidth = 0.8) +
  annotate("text",
           x = mean(games$metascore) + 1.5, y = 430,
           label = paste0("Mean = ", round(mean(games$metascore), 1)),
           hjust = 0, colour = "red", size = 3.5) +
  scale_x_continuous(breaks = seq(0, 100, 10)) +
  labs(title    = "Distribution of Metascores",
       subtitle = paste0("Mean = ", round(mean(games$metascore), 1),
                         "   Median = ", median(games$metascore),
                         "   SD = ", round(sd(games$metascore), 1)),
       x = "Metascore", y = "Count") +
  theme_minimal()

lm_gap          <- lm(user_score ~ metascore, data = games)
games$resid_gap <- residuals(lm_gap)

critics_over <- games %>% arrange(resid_gap)       %>%
  slice_head(n = 8) %>% pull(game)
users_over   <- games %>% arrange(desc(resid_gap)) %>%
  slice_head(n = 5) %>% pull(game)

games <- games %>%
  mutate(gap_label = if_else(
    game %in% c(critics_over, users_over),
    str_trunc(game, 22), NA_character_))

ggplot(games, aes(x = metascore, y = user_score)) +
  geom_point(aes(colour = is.na(gap_label),
                 alpha  = is.na(gap_label)),
             pch = 16, size = 1.3) +
  scale_colour_manual(values = c("FALSE" = "#E63946", "TRUE" = "grey60")) +
  scale_alpha_manual( values = c("FALSE" = 0.9,       "TRUE" = 0.2)) +
  geom_smooth(method = "lm", formula = "y ~ x",
              se = FALSE, colour = "#3E7CB1", linewidth = 0.9) +
  geom_abline(slope = 1, intercept = 0,
              linetype = "dashed", colour = "grey30", linewidth = 0.6) +
  geom_text_repel(aes(label = gap_label), size = 2.4,
                  max.overlaps = 15, segment.alpha = 0.5,
                  box.padding = 0.4) +
  scale_x_continuous(limits = c(0, 100)) +
  scale_y_continuous(limits = c(0, 100)) +
  labs(title    = "Critic Scores vs. User Scores",
       subtitle = "Dashed = perfect agreement | Red = largest disagreements",
       x = "Metascore (critics)", y = "User Score") +
  theme_minimal() +
  theme(legend.position = "none")

p_genre <- games %>%
  mutate(genre = fct_reorder(genre, metascore, .fun = median)) %>%
  ggplot(aes(x = genre, y = metascore)) +
  geom_boxplot(fill = "#3E7CB1", alpha = 0.7, outlier.size = 0.5) +
  geom_point(stat = "summary", fun = mean, colour = "red", size = 1.8) +
  coord_flip() +
  labs(title = "By Genre", x = NULL, y = "Metascore") +
  theme_minimal(base_size = 9)

top_plat_eda <- c("PC","PS4","XONE","Switch","3DS","VITA","WIIU")
p_platform <- games %>%
  filter(platform %in% top_plat_eda) %>%
  mutate(platform = fct_reorder(platform, metascore, .fun = median)) %>%
  ggplot(aes(x = platform, y = metascore)) +
  geom_boxplot(fill = "#E8A838", alpha = 0.7, outlier.size = 0.5) +
  geom_point(stat = "summary", fun = mean, colour = "red", size = 1.8) +
  coord_flip() +
  labs(title = "By Platform", x = NULL, y = "Metascore") +
  theme_minimal(base_size = 9)

grid.arrange(p_genre, p_platform, ncol = 2)

p_rating <- games %>%
  filter(rating %in% c("E","E10+","T","M")) %>%
  mutate(rating = fct_reorder(rating, metascore, .fun = median)) %>%
  ggplot(aes(x = rating, y = metascore)) +
  geom_boxplot(fill = "#3E7CB1", alpha = 0.7, outlier.size = 0.5) +
  geom_point(stat = "summary", fun = mean, colour = "red", size = 1.8) +
  coord_flip() +
  labs(title = "By ESRB Rating", x = NULL, y = "Metascore") +
  theme_minimal(base_size = 9)

p_timing <- games %>%
  mutate(timing = if_else(is_holiday_release,
                          "Holiday\n(Nov-Dec)", "Rest of\nYear")) %>%
  ggplot(aes(x = timing, y = metascore, fill = timing)) +
  geom_boxplot(alpha = 0.7, outlier.size = 0.5, show.legend = FALSE) +
  geom_point(stat = "summary", fun = mean, colour = "red", size = 2.5) +
  scale_fill_manual(values = c("Holiday\n(Nov-Dec)" = "#E8A838",
                                "Rest of\nYear"     = "#3E7CB1")) +
  labs(title = "By Release Timing", x = NULL, y = "Metascore") +
  theme_minimal(base_size = 9)

grid.arrange(p_rating, p_timing, ncol = 2)

games %>%
  group_by(release_year) %>%
  summarise(mean_meta = mean(metascore),
            se        = sd(metascore) / sqrt(n()),
            n         = n(), .groups = "drop") %>%
  ggplot(aes(x = release_year, y = mean_meta)) +
  geom_ribbon(aes(ymin = mean_meta - se, ymax = mean_meta + se),
              fill = "#3E7CB1", alpha = 0.25) +
  geom_line(colour = "#3E7CB1", linewidth = 1) +
  geom_point(aes(size = n), colour = "#3E7CB1", alpha = 0.9) +
  scale_x_continuous(breaks = 2011:2019) +
  scale_size_continuous(range = c(2, 6)) +
  labs(title    = "Average Metascore by Release Year",
       subtitle = "Ribbon = plus/minus 1 SE | Point size = number of games",
       x = "Release Year", y = "Mean Metascore", size = "# Games") +
  theme_minimal()

set.seed(42)
lm_fit <- train(metascore ~ ., data = train_df, method = "lm",
                trControl = fit_ctrl, preProcess = c("center", "scale"))
lm_test_pred <- predict(lm_fit, newdata = test_df)

model_results <- bind_rows(model_results, tibble(
  Model      = "Linear Regression",
  `CV RMSE`  = lm_fit$results$RMSE,
  `CV R2`    = lm_fit$results$Rsquared,
  `Test RMSE`= rmse(test_df[[TARGET]], lm_test_pred),
  `Test R2`  = rsq(test_df[[TARGET]],  lm_test_pred)
))

set.seed(42)
rf_fit <- train(
  metascore ~ ., data = train_df, method = "ranger",
  num.trees = 200, trControl = fit_ctrl,
  tuneGrid  = expand.grid(mtry = c(3, 5, 7),
                          splitrule = "variance",
                          min.node.size = c(5, 10))
)
rf_test_pred <- predict(rf_fit, newdata = test_df)

model_results <- bind_rows(model_results, tibble(
  Model      = "Random Forest",
  `CV RMSE`  = min(rf_fit$results$RMSE),
  `CV R2`    = rf_fit$results$Rsquared[which.min(rf_fit$results$RMSE)],
  `Test RMSE`= rmse(test_df[[TARGET]], rf_test_pred),
  `Test R2`  = rsq(test_df[[TARGET]],  rf_test_pred)
))

set.seed(42)
gbm_default <- train(metascore ~ ., data = train_df, method = "gbm",
                     trControl = fit_ctrl, verbose = FALSE)
gbm_d_pred <- predict(gbm_default, newdata = test_df)

model_results <- bind_rows(model_results, tibble(
  Model      = "GBM Default",
  `CV RMSE`  = min(gbm_default$results$RMSE),
  `CV R2`    = gbm_default$results$Rsquared[which.min(gbm_default$results$RMSE)],
  `Test RMSE`= rmse(test_df[[TARGET]], gbm_d_pred),
  `Test R2`  = rsq(test_df[[TARGET]],  gbm_d_pred)
))

grid1 <- expand.grid(
  n.trees = c(100, 300, 500, 750), shrinkage = c(0.05, 0.1, 0.2),
  interaction.depth = 3, n.minobsinnode = 10
)
set.seed(42)
gbm_s1 <- train(metascore ~ ., data = train_df, method = "gbm",
                trControl = fit_ctrl, tuneGrid = grid1, verbose = FALSE)
best1      <- gbm_s1$bestTune
gbm_s1_pred <- predict(gbm_s1, newdata = test_df)

model_results <- bind_rows(model_results, tibble(
  Model      = "GBM Tuned Step 1",
  `CV RMSE`  = min(gbm_s1$results$RMSE),
  `CV R2`    = gbm_s1$results$Rsquared[which.min(gbm_s1$results$RMSE)],
  `Test RMSE`= rmse(test_df[[TARGET]], gbm_s1_pred),
  `Test R2`  = rsq(test_df[[TARGET]],  gbm_s1_pred)
))

gbm_s1$results %>%
  mutate(shrinkage = factor(shrinkage)) %>%
  ggplot(aes(x = n.trees, y = RMSE, colour = shrinkage, group = shrinkage)) +
  geom_line(linewidth = 0.8) + geom_point(size = 2) +
  scale_colour_brewer(palette = "Set1") +
  labs(title    = "GBM Step 1: Number of Trees vs. Learning Rate",
       subtitle = "3-fold cross-validation RMSE",
       x = "Number of Trees", y = "CV RMSE",
       colour = "Shrinkage") +
  theme_minimal()

grid2 <- expand.grid(
  n.trees = best1$n.trees, shrinkage = best1$shrinkage,
  interaction.depth = c(2, 3, 4, 5), n.minobsinnode = c(5, 10, 20)
)
set.seed(42)
gbm_s2 <- train(metascore ~ ., data = train_df, method = "gbm",
                trControl = fit_ctrl, tuneGrid = grid2, verbose = FALSE)
best2 <- gbm_s2$bestTune

grid_final <- expand.grid(
  n.trees = c(500, 1000, 1500), shrinkage = c(0.01, 0.025, 0.05),
  interaction.depth = best2$interaction.depth,
  n.minobsinnode    = best2$n.minobsinnode
)
set.seed(42)
gbm_final <- train(metascore ~ ., data = train_df, method = "gbm",
                   trControl = fit_ctrl, tuneGrid = grid_final, verbose = FALSE)
best_final   <- gbm_final$bestTune
gbm_f_pred   <- predict(gbm_final, newdata = test_df)
final_test_rmse <- rmse(test_df[[TARGET]], gbm_f_pred)

model_results <- bind_rows(model_results, tibble(
  Model      = "GBM Final (Tuned)",
  `CV RMSE`  = min(gbm_final$results$RMSE),
  `CV R2`    = gbm_final$results$Rsquared[which.min(gbm_final$results$RMSE)],
  `Test RMSE`= final_test_rmse,
  `Test R2`  = rsq(test_df[[TARGET]], gbm_f_pred)
))

gbm_final$results %>%
  mutate(shrinkage = factor(shrinkage)) %>%
  ggplot(aes(x = n.trees, y = RMSE, colour = shrinkage, group = shrinkage)) +
  geom_line(linewidth = 0.9) + geom_point(size = 2) +
  scale_colour_brewer(palette = "Set1") +
  labs(title    = "GBM Final Step: Trees vs. Learning Rate",
       subtitle = "3-fold cross-validation RMSE",
       x = "Number of Trees", y = "CV RMSE",
       colour = "Shrinkage") +
  theme_minimal()

kable(model_results, digits = 3,
      caption = paste("Model comparison. CV = 3-fold cross-validation on",
                      "training set. RMSE values are in Metascore points (0--100 scale)."),
      booktabs = TRUE,
      align = c("l", "r", "r", "r", "r"))

var_imp <- summary(gbm_final$finalModel, plotit = FALSE,
                   n.trees = best_final$n.trees) %>%
  as_tibble() %>%
  rename(Feature = var, Importance = rel.inf) %>%
  slice_head(n = 15) %>%
  mutate(Feature = fct_reorder(Feature, Importance))

ggplot(var_imp, aes(x = Importance, y = Feature)) +
  geom_col(fill = "steelblue", alpha = 0.85) +
  geom_col(data = var_imp %>% slice_tail(n = 1),
           fill = "#E63946", alpha = 0.9) +
  scale_x_continuous(labels = function(x) paste0(round(x, 1), "%")) +
  labs(title    = "GBM Variable Importance (Top 15)",
       subtitle = "Red = most important feature",
       x = "Relative Influence (%)", y = NULL) +
  theme_classic()

tibble(actual = test_df[[TARGET]], predicted = gbm_f_pred) %>%
  ggplot(aes(x = actual, y = predicted)) +
  geom_point(alpha = 0.3, colour = "steelblue", size = 1.2) +
  geom_abline(slope = 1, intercept = 0,
              linetype = "dashed", colour = "red", linewidth = 0.8) +
  scale_x_continuous(limits = c(0, 100)) +
  scale_y_continuous(limits = c(0, 100)) +
  labs(title    = "Predicted vs. Actual Metascore (Test Set)",
       subtitle = paste0("Final GBM  |  RMSE = ", round(final_test_rmse, 2),
                         "   R\u00B2 = ",
                         round(rsq(test_df[[TARGET]], gbm_f_pred), 3)),
       x = "Actual Metascore", y = "Predicted Metascore") +
  theme_classic()
