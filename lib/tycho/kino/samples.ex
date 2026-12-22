if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Samples do
    @moduledoc """
    What the model produces, epoch by epoch: text it generates, answers it gives, images
    it reconstructs. A function of the weights makes the samples; the widget runs it at
    the start and after every epoch, and keeps every result.

        Tycho.Kino.Samples.new(fn state ->
          Enum.map(prompts, &complete(model, state, &1))
        end)

    The function receives the weights as `Axon.predict/4` takes them (an
    `Axon.ModelState`), or `fn state, epoch -> ... end` for the epoch too (`nil` before
    the first one). What it returns decides how it is shown:

      * a string, or a list of strings, as text;
      * a list of `{input, output}` or `{input, output, expected}` tuples, or of maps with
        `:output` (and `:input`, `:expected`): as a table; with `expected`, each output is
        marked right or wrong and the epoch gets a score;
      * a tensor of images (`{n, h, w}`, `{n, h, w, c}`, channels first, or rows with
        `image: {h, w}`): as pictures (see `Tycho.Image`);
      * anything else: inspected.

    Two views: one epoch at a time with a slider, or all of them as a timeline (one row
    per epoch, so an answer can be followed as it forms).

    The function runs in the background: training does not wait for it. If an epoch ends
    while it is still running, that epoch is skipped (the latest waiting one runs next), and
    the widget says how many were skipped and how long the function takes.

    Images are drawn on a scale that stays the same from one epoch to the next when their
    values allow it: 0 to 1, -1 to 1, or 0 to 255 for integers. Others are scaled to the
    lowest and highest value of each epoch, and the widget says so. An output and its
    expected value are compared by value: tensors by their numbers, `2.0` as `2`.

    ## Without the model

    A training that makes its samples itself, in Python (`run.samples`) or in a loop of yours
    (`Tycho.Samples.emit/2`), sends them, and a recording keeps them:

        Tycho.Kino.Samples.new(run: "gan")

    takes those, with no function. It takes the options `:keep`, `:run` and `:id`.

    It follows one training at a time: another that trains meanwhile is left out, and the
    widget says so. One that goes on from an epoch keeps the samples before it; a new one
    starts over.

    Options:
      * `:every`: make samples every N epochs (default 1);
      * `:image`: the layout of image outputs, when they are flat rows;
      * `:keep`: how many epochs to keep (default 200; beyond it, older ones are
        thinned out);
      * `:run`: only watch the run with this name;
      * `:id`: listener id (default `:tycho_samples`).
    """

    use Kino.JS
    use Kino.JS.Live
    use Tycho.Kino.Assets, "samples.js"

    alias Tycho.{History, Predict}
    alias Tycho.Kino.Follow

    @doc "See the moduledoc."
    def new(fun \\ [], opts \\ [])

    def new(sent, []) when is_list(sent) do
      Tycho.Args.options!(sent, ~w(keep run id)a, "Tycho.Kino.Samples.new/1, without a function")
      keep = positive!(:keep, Keyword.get(sent, :keep, 200))

      widget =
        Kino.JS.Live.new(__MODULE__, %{fun: nil, image: nil, keep: keep, every: 1})

      Tycho.listen(
        Keyword.get(sent, :id, :tycho_samples),
        fn
          _measurements, %{type: type} = meta when type in [:start, :samples, :epoch, :done] ->
            meta = Map.take(meta, [:type, :run, :epoch, :step, :samples, :language])
            Kino.JS.Live.cast(widget, {:event, meta, self(), nil})

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, sent)
      )

      widget
    end

    def new(fun, opts) when is_function(fun, 1) or is_function(fun, 2) do
      Tycho.Args.options!(opts, ~w(every image keep run id)a, "Tycho.Kino.Samples.new/2")
      every = positive!(:every, Keyword.get(opts, :every, 1))
      keep = positive!(:keep, Keyword.get(opts, :keep, 200))
      image!(opts[:image])

      widget =
        Kino.JS.Live.new(__MODULE__, %{fun: fun, image: opts[:image], keep: keep, every: every})

      Tycho.listen(
        Keyword.get(opts, :id, :tycho_samples),
        fn
          _measurements, %{type: type} = meta when type in [:start, :epoch, :done] ->
            Kino.JS.Live.cast(
              widget,
              {:event, Map.take(meta, [:type, :run, :epoch]), self(), meta[:params]}
            )

          _, _ ->
            :ok
        end,
        Tycho.Kino.Assets.listening(widget, opts)
      )

      widget
    end

    def new(other, _opts) do
      raise ArgumentError,
            "Tycho.Kino.Samples.new/2 takes fn state -> ... end or fn state, epoch -> ... end, " <>
              "got: #{inspect(other)}"
    end

    defp positive!(_key, n) when is_integer(n) and n > 0, do: n

    defp positive!(key, other),
      do: raise(ArgumentError, "#{key}: must be a positive integer, got: #{inspect(other)}")

    defp image!(image) when image in [nil, true, false], do: :ok

    defp image!({h, w} = image) when is_integer(h) and is_integer(w) and h > 0 and w > 0,
      do: image

    defp image!({h, w, c} = image)
         when is_integer(h) and is_integer(w) and h > 0 and w > 0 and c in [1, 3],
         do: image

    defp image!(other) do
      raise ArgumentError,
            "image: must be {h, w} or {h, w, c} (c 1 or 3), true or false, got: #{inspect(other)}"
    end

    @impl true
    def init(opts, ctx) do
      {:ok,
       assign(ctx,
         fun: opts.fun,
         image: opts.image,
         keep: opts.keep,
         every: opts.every,
         entries: [],
         key: 0,
         worker: nil,
         waiting: nil,
         skipped: 0,
         follow: Follow.new(),
         nothing: nil,
         left: nil
       )}
    end

    @impl true
    def handle_connect(ctx), do: {:ok, view(ctx.assigns), ctx}

    @impl true
    def handle_cast({:event, meta, pid, params}, ctx) do
      # Samples tell which training is on, as its steps and epochs do.
      seen = if meta.type == :samples, do: %{meta | type: :step}, else: meta

      case Follow.event(ctx.assigns.follow, seen, pid) do
        {:leave, follow, nil} ->
          {:noreply, assign(ctx, follow: follow)}

        {:leave, follow, name} ->
          ctx = assign(ctx, follow: follow)
          {:noreply, note(ctx, left: Follow.left_out(name, follow))}

        {:clear, follow} ->
          ctx = ctx |> assign(follow: follow, left: nil) |> restart(nil)
          {:noreply, sample(ctx, meta, params)}

        # The same one, from an epoch: what it had until there stays, and its weights at
        # the start are those of the epoch before, already made.
        {:goes_on, follow} ->
          {:noreply, ctx |> assign(follow: follow) |> restart(meta.epoch)}

        {:keep, follow} ->
          {:noreply, ctx |> assign(follow: follow) |> sample(meta, params)}
      end
    end

    defp sample(ctx, %{type: :samples} = meta, _params) do
      entry = Map.merge(Tycho.Samples.shown(meta), %{epoch: meta[:epoch], step: meta[:step]})

      ctx
      |> assign(keep: min(ctx.assigns.keep, fit(entry)))
      |> note(nothing: nil)
      |> push(entry)
    end

    defp sample(%{assigns: %{fun: nil, entries: []}} = ctx, %{type: type} = meta, _params)
         when type in [:epoch, :done] do
      how =
        if meta[:language] == "python",
          do: "run.samples(...) sends them.",
          else: "Tycho.Samples.emit/2 sends them, or give the function that makes them."

      note(ctx,
        nothing: "This training has sent no samples#{if type == :epoch, do: " yet"}: #{how}"
      )
    end

    defp sample(%{assigns: %{fun: nil}} = ctx, _meta, _params), do: ctx

    defp sample(ctx, %{type: :start}, params) when params in [nil, %{}], do: ctx

    defp sample(ctx, %{type: type}, params)
         when type in [:start, :epoch] and params in [nil, %{}] do
      note(ctx,
        nothing:
          "This training sends no weights, so there are no samples to make: see params: of " <>
            "Tycho.Axon.attach/2 or of Tycho.Loop."
      )
    end

    # A training that goes on from an epoch starts with the weights of the one before.
    defp sample(ctx, %{type: :start} = meta, params) do
      epoch = if Follow.goes_on?(meta), do: meta.epoch - 1
      ctx |> note(nothing: nil) |> run(epoch, params)
    end

    defp sample(ctx, %{type: :epoch, epoch: epoch}, params) do
      ctx = note(ctx, nothing: nil)
      if rem(epoch + 1, ctx.assigns.every) == 0, do: run(ctx, epoch, params), else: ctx
    end

    defp sample(ctx, _meta, _params), do: ctx

    # A new training drops what was still being made for the one before; one that goes on
    # from `before` keeps the samples of the epochs before it.
    defp restart(ctx, before) do
      with {ref, _epoch, pid, _t} <- ctx.assigns.worker do
        Process.demonitor(ref, [:flush])
        Process.exit(pid, :kill)
      end

      kept =
        if before,
          do: Enum.filter(ctx.assigns.entries, &(&1.epoch == nil or &1.epoch < before)),
          else: []

      ctx = assign(ctx, entries: kept, waiting: nil, worker: nil, skipped: 0, nothing: nil)
      broadcast_event(ctx, "reset", view(ctx.assigns))
      ctx
    end

    defp note(ctx, notes) do
      next = assign(ctx, notes)
      notes = Map.take(next.assigns, [:nothing, :left])

      if notes != Map.take(ctx.assigns, [:nothing, :left]),
        do: broadcast_event(next, "notes", notes)

      next
    end

    @impl true
    def handle_info(
          {:DOWN, ref, :process, _, reason},
          %{assigns: %{worker: {ref, epoch, _, started}}} = ctx
        ) do
      entry =
        case reason do
          {:shutdown, {:samples, shown}} -> shown
          other -> %{kind: "error", message: "the function stopped: #{inspect(other)}"}
        end

      ms = System.monotonic_time(:millisecond) - started
      ctx = ctx |> assign(worker: nil) |> push(Map.merge(entry, %{epoch: epoch, ms: ms}))

      ctx =
        case ctx.assigns.waiting do
          nil -> ctx
          {epoch, params} -> ctx |> assign(waiting: nil) |> run(epoch, params)
        end

      {:noreply, ctx}
    end

    def handle_info(_msg, ctx), do: {:noreply, ctx}

    defp push(ctx, entry) do
      key = ctx.assigns.key + 1
      entry = Map.put(entry, :key, key)
      entries = History.push(ctx.assigns.entries, entry, ctx.assigns.keep)
      ctx = assign(ctx, entries: entries, key: key)

      # Only the new entry goes, with the keys still kept (older ones may be thinned out).
      broadcast_event(ctx, "entry", %{
        entry: entry,
        keys: Enum.map(ctx.assigns.entries, & &1.key),
        skipped: ctx.assigns.skipped
      })

      ctx
    end

    # How many of the images sent fit in a page: all of them go to one that opens.
    @page 16_000_000
    defp fit(%{kind: "images", images: %{data: data}}),
      do: max(8, div(@page, max(1, data |> Enum.map(&byte_size/1) |> Enum.sum())))

    defp fit(_entry), do: 200

    # One run at a time; an epoch that ends meanwhile waits, and replaces any that was
    # already waiting, which is then skipped.
    defp run(%{assigns: %{worker: {_, _, _, _}}} = ctx, epoch, params) do
      skipped = ctx.assigns.skipped + if ctx.assigns.waiting, do: 1, else: 0
      assign(ctx, waiting: {epoch, params}, skipped: skipped)
    end

    defp run(ctx, epoch, params) do
      %{fun: fun, image: image} = ctx.assigns

      {pid, ref} =
        spawn_monitor(fn ->
          shown =
            try do
              state = Predict.model_state(params)

              out =
                Tycho.Busy.run(fn ->
                  if is_function(fun, 2), do: fun.(state, epoch), else: fun.(state)
                end)

              show(out, image)
            rescue
              e -> %{kind: "error", message: Exception.message(e)}
            catch
              :throw, value -> %{kind: "error", message: "the function threw #{inspect(value)}"}
              :exit, why -> %{kind: "error", message: "the function exited: #{inspect(why)}"}
            end

          exit({:shutdown, {:samples, shown}})
        end)

      broadcast_event(ctx, "busy", %{epoch: epoch})
      assign(ctx, worker: {ref, epoch, pid, System.monotonic_time(:millisecond)})
    end

    defp view(a) do
      busy = with {_, e, _, t} <- a.worker, do: {e, t}, else: (_ -> nil)

      %{
        entries: Enum.reverse(a.entries),
        busy: busy != nil,
        busy_epoch: busy && elem(busy, 0),
        busy_ms: busy && System.monotonic_time(:millisecond) - elem(busy, 1),
        skipped: a.skipped,
        nothing: a.nothing,
        left: a.left
      }
    end

    @doc false
    defdelegate show(out, image \\ nil), to: Tycho.Samples
  end
end
