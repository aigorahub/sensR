context("Test of general functionality")

test_that("citation reports year", {
    txt <- citation("sensR", lib.loc = .libPaths())
    expect_true(as.logical(grep("year", txt)))
})

