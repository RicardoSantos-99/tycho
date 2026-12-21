defmodule Tycho.Kino.Assets do
  @moduledoc false
  # Registers a widget's JavaScript with Kino.JS: `use Tycho.Kino.Assets, "x.js"`
  # serves lib/tycho/kino/x.js as main.js, and every file it imports ("./y.js",
  # followed through their own imports) under its own name. Each is read at compile
  # time and recompiles the widget when it changes.
  #
  # It also gives the widget what it says when another one takes its place as the
  # listener of a training (the same `id:` and `run:`): see `listening/2`.

  @dir __DIR__

  defmacro __using__(main) do
    quote bind_quoted: [main: main] do
      for {name, path} <- Tycho.Kino.Assets.files(main) do
        Module.put_attribute(__MODULE__, :external_resource, path)
        Module.put_attribute(__MODULE__, :inline_assets, {name, File.read!(path)})
      end

      @before_compile Tycho.Kino.Assets
    end
  end

  @doc """
  The options of `Tycho.listen/3` for `widget`: the run it follows, and the notice it shows
  if another one takes its place. A cell evaluated again replaces its own widget, which is
  gone from the page: nobody sees that notice.
  """
  def listening(widget, opts) do
    Keyword.take(opts, [:run]) ++ [replaced: fn -> send(widget.pid, :tycho_replaced) end]
  end

  @doc """
  The runs a widget follows from its `:runs` or `:run` option, as strings (`nil`: every
  run). `who` names the function in the error.
  """
  def only!(opts, who) do
    case {Keyword.fetch(opts, :runs), Keyword.fetch(opts, :run)} do
      {{:ok, _}, {:ok, _}} ->
        raise ArgumentError, "#{who}: give :runs or :run, not both"

      {{:ok, runs}, :error} when is_list(runs) ->
        Enum.map(runs, &to_string/1)

      {{:ok, runs}, :error} ->
        raise ArgumentError,
              "#{who}: runs: must be a list of run names, " <>
                "got: #{inspect(runs)} (for one run, run: #{inspect(runs)})"

      {:error, {:ok, run}} ->
        [to_string(run)]

      {:error, :error} ->
        nil
    end
  end

  @replaced "Another widget of this kind took this one's place: this one no longer follows " <>
              "the training. To keep both, give one of them an id of its own (id: :second) " <>
              "or each the run it follows (run:)."

  @doc "What a replaced widget says."
  def replaced, do: @replaced

  # Around the widget's own callbacks: the notice goes to the pages that show it now, and to
  # those that open later (two widgets made in one cell are drawn after the second one).
  defmacro __before_compile__(env) do
    info? = Module.defines?(env.module, {:handle_info, 2})

    quote do
      defoverridable handle_connect: 1

      def handle_connect(ctx) do
        if ctx.assigns[:tycho_replaced], do: send(self(), :tycho_replaced)
        super(ctx)
      end

      if unquote(info?), do: defoverridable(handle_info: 2)

      def handle_info(:tycho_replaced, ctx) do
        Kino.JS.Live.Context.broadcast_event(ctx, "tycho_replaced", Tycho.Kino.Assets.replaced())
        {:noreply, Kino.JS.Live.Context.assign(ctx, tycho_replaced: true)}
      end

      if unquote(info?) do
        def handle_info(message, ctx), do: super(message, ctx)
      else
        def handle_info(_message, ctx), do: {:noreply, ctx}
      end
    end
  end

  @doc "`{served name, path}` of `main` (as main.js) and of everything it imports."
  def files(main) do
    [
      {"main.js", Path.join(@dir, main)}
      | for(f <- imports([main], []), do: {f, Path.join(@dir, f)})
    ]
  end

  defp imports([], seen), do: Enum.reverse(seen)

  defp imports([file | rest], seen) do
    found =
      Regex.scan(~r/from\s+"\.\/([a-z0-9_]+\.js)"/, File.read!(Path.join(@dir, file)),
        capture: :all_but_first
      )
      |> List.flatten()
      |> Enum.reject(&(&1 in seen))
      |> Enum.uniq()

    imports(rest ++ found, Enum.reverse(found, seen))
  end
end
