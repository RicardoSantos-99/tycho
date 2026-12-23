defmodule Tycho.MixProject do
  use Mix.Project

  @version "0.4.0"
  @source_url "https://github.com/RicardoSantos-99/tycho"

  def project do
    [
      app: :tycho,
      version: @version,
      elixir: "~> 1.15",
      start_permanent: Mix.env() == :prod,
      deps: deps(),
      test_ignore_filters: [&String.starts_with?(&1, "test/support/")],
      description:
        "Watch, diagnose and steer neural network training in Elixir: live widgets for " <>
          "Livebook, findings that say what went wrong, and what-if experiments on a " <>
          "running training. For Axon, PyTorch and hand-written loops.",
      name: "Tycho",
      source_url: @source_url,
      package: package(),
      docs: docs(),
      aliases: [docs: ["docs", &plain_titles/1]]
    ]
  end

  defp package do
    [
      licenses: ["Apache-2.0"],
      links: %{"GitHub" => @source_url},
      # The Python package is the part a Python training imports; its tests stay here.
      files: ~w(lib priv/python/tycho/*.py priv/python/pyproject.toml .formatter.exs mix.exs
                README.md CHANGELOG.md LICENSE)
    ]
  end

  # ExDoc writes every page title as "Page (em dash) Project", with no option for it: this
  # leaves a plain hyphen. `mix hex.publish` builds the docs with this alias too.
  defp plain_titles(_args) do
    for path <- Path.wildcard("doc/*.html") do
      html = File.read!(path)
      plain = Regex.replace(~r{<title>.*?</title>}s, html, &String.replace(&1, "\u2014", "-"))
      if plain != html, do: File.write!(path, plain)
    end
  end

  def application, do: [extra_applications: [:logger]]

  defp deps do
    [
      {:telemetry, "~> 1.2"},
      # Nx and Axon: the versions the CI tests, the ones in mix.lock and the newest.
      {:nx, "~> 0.13 or ~> 1.0"},
      # Optional: code that only emits events, or reads recordings, needs none of them.
      # Axon for its loops; Kino for the widgets; Pythonx for a training in Python (0.4.11
      # stops freeing too early the objects sent with send_tagged_object).
      {:axon, "~> 0.8", optional: true},
      {:kino, "~> 0.19", optional: true},
      {:pythonx, "~> 0.4.11", optional: true},
      {:ex_doc, "~> 0.40", only: :dev, runtime: false}
    ]
  end

  @guides ~w(getting_started before_training is_it_learning generalizing something_broken
             is_it_fast_enough learning_rate_and_optimizers how_is_it_learning hyperparameters
             is_the_difference_real what_if what_is_it_getting_wrong for_whom_does_it_fail
             can_its_confidence_be_trusted
             when_the_target_is_a_number one_answer_per_pixel
             convolutions why_this_prediction
             record_and_replay training_elsewhere from_python outside_livebook without_axon)

  defp docs do
    [
      main: "getting_started",
      source_ref: "v#{@version}",
      extras: Enum.map(@guides, &"guides/#{&1}.md") ++ ["CHANGELOG.md"],
      assets: %{"guides/images" => "images"},
      groups_for_extras: [Guides: ~r{guides/}],
      groups_for_modules: [
        Core: [Tycho, Tycho.Axon, Tycho.Control, Tycho.Checkpoint, Tycho.Kino],
        # Before Widgets: a module goes to the first group that names it.
        Experimental: [
          Tycho.WhatIf,
          Tycho.Fork,
          Tycho.Loop,
          Tycho.Flight,
          Tycho.Python,
          Tycho.Predictions,
          Tycho.Samples,
          Tycho.Remote,
          Tycho.Search,
          Tycho.Seeds,
          Tycho.Versus,
          Tycho.Race,
          Tycho.Genetic,
          Tycho.Landscape,
          Tycho.Sharpness,
          Tycho.Manifold,
          Tycho.Attention,
          Tycho.Attribution,
          Tycho.Selection,
          Tycho.Forecast,
          Tycho.Labels,
          Tycho.Anomaly,
          Tycho.Kino.WhatIf,
          Tycho.Kino.Fork,
          Tycho.Kino.Flight,
          Tycho.Kino.Seeds,
          Tycho.Kino.Versus,
          Tycho.Kino.Search,
          Tycho.Kino.Attention,
          Tycho.Kino.Attribution,
          Tycho.Kino.Landscape,
          Tycho.Kino.Sharpness,
          Tycho.Kino.Race,
          Tycho.Kino.Generations,
          Tycho.Kino.Forecast,
          Tycho.Kino.Labels,
          Tycho.Kino.Anomaly
        ],
        Widgets: [~r/^Tycho\.Kino\./],
        Analysis: [
          Tycho.Calibration,
          Tycho.Data,
          Tycho.Diagnosis,
          Tycho.Examples,
          Tycho.Health,
          Tycho.LRFinder,
          Tycho.Performance,
          Tycho.Regression,
          Tycho.Slices,
          Tycho.Threshold
        ],
        "Runs and recordings": [
          Tycho.Run,
          Tycho.Runs,
          Tycho.Recorder,
          Tycho.Report,
          Tycho.Terminal,
          Tycho.CLI
        ],
        "Building blocks": [
          Tycho.Architecture,
          Tycho.Blocks,
          Tycho.Conv,
          Tycho.Embeddings,
          Tycho.Image,
          Tycho.Topology
        ]
      ]
    ]
  end
end
