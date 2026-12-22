if Code.ensure_loaded?(Kino.JS.Live) do
  defmodule Tycho.Kino.Sent do
    @moduledoc false
    # The widgets of predictions (`new(model, x, y, opts)`), made without the model and the
    # data (`new(opts)`): a training that predicts by itself sends its answers, and which rows
    # they are of, in `:predictions` events (`Tycho.Predictions`).
    #
    # What the widget needs of the data (`setup/4`, which `new/4` calls too) is only known with
    # the first of them. Until then the widget waits, and says for what. When they come, or
    # when another training sends other rows, it is set up as if it were made now, and the pages
    # that show it start again ("restart", in ui.js).
    #
    # `use` it before Tycho.Kino.Assets, whose own callbacks go around these.
    alias Tycho.Kino.{Assets, Follow, Relay}
    alias Tycho.{Diagnosis, Predictions}

    # What a training sends once, and maybe not all of it at the same epoch.
    @once [:inputs, :texts, :classes, :features, :categories]

    # The epochs kept until the rows themselves come: the callbacks in Python send those of a
    # large validation set at the second one.
    @early 3

    defmacro __using__(_) do
      quote do
        @before_compile Tycho.Kino.Sent
      end
    end

    defmacro __before_compile__(_env) do
      quote do
        defoverridable init: 2, handle_connect: 1, handle_cast: 2

        def init(%{sent: _} = args, ctx), do: {:ok, Tycho.Kino.Sent.init(args, ctx)}
        def init(args, ctx), do: super(args, ctx)

        def handle_connect(%{assigns: %{sent: %{waiting: true}}} = ctx),
          do: {:ok, Tycho.Kino.Sent.payload(ctx), ctx}

        def handle_connect(ctx) do
          {:ok, payload, ctx} = super(ctx)
          {:ok, Tycho.Kino.Sent.mark(payload, ctx), ctx}
        end

        def handle_cast({:event, meta, pid, {:sent, event}}, ctx),
          do: {:noreply, Tycho.Kino.Sent.take(__MODULE__, ctx, meta, pid, event)}

        def handle_cast(message, %{assigns: %{sent: %{waiting: true}}} = ctx),
          do: {:noreply, Tycho.Kino.Sent.wait(message, ctx)}

        def handle_cast(message, ctx), do: super(message, ctx)
      end
    end

    @doc """
    The widget of `module` that waits for predictions. `task` is what it is for, `finish`
    whether it reports findings once the training ends.
    """
    def widget(module, task, opts, id, finish) do
      id = Keyword.get(opts, :id, id)

      widget =
        Kino.JS.Live.new(module, %{
          sent: %{task: task, opts: Keyword.put(opts, :id, id), to: Diagnosis.reports_to()}
        })

      relay = Relay.start(widget)

      Tycho.listen(
        id,
        fn _measurements, meta ->
          case meta do
            %{type: :start} ->
              Relay.cast(relay, {:event, brief(meta), self(), nil})

            %{type: :predictions} ->
              # They are of an epoch, whose own event comes after them.
              brief = %{brief(meta) | type: :epoch}
              event = {:sent, Map.take(meta, [:epoch, :predictions])}
              # A widget behind the training skips epochs, but not what is only sent once.
              key = if not once?(meta), do: {:epoch, meta[:run], self()}
              Relay.cast(relay, {:event, brief, self(), event}, key)

            %{type: :done} ->
              Relay.cast(relay, {:event, brief(meta), self(), nil})
              if finish, do: Relay.finish(relay)

            _ ->
              :ok
          end
        end,
        Assets.listening(widget, opts)
      )

      widget
    end

    defp brief(meta), do: Map.take(meta, [:type, :run, :epoch])

    defp once?(%{predictions: %{} = p}),
      do: Enum.any?([:inputs, :texts, :classes], &(p[&1] != nil))

    defp once?(_), do: false

    def init(%{sent: %{task: task, opts: opts, to: to}}, ctx) do
      Diagnosis.report_to(to)

      Kino.JS.Live.Context.assign(ctx,
        sent: %{
          task: task,
          opts: opts,
          waiting: true,
          shows: nil,
          brought: %{},
          early: [],
          times: 0,
          text: nil
        },
        follow: Follow.new(),
        left: nil
      )
    end

    @doc "What a page shows until there are predictions."
    def payload(ctx) do
      s = ctx.assigns.sent
      %{sent: s.times, waiting: s.text || waiting(s.task), left: ctx.assigns.left}
    end

    @doc "What a page is told besides what the widget draws: that it may have to start again."
    def mark(payload, %{assigns: %{sent: %{times: times}}}), do: Map.put(payload, :sent, times)
    def mark(payload, _ctx), do: payload

    @how "run.predictions(...) in Python, Tycho.Predictions.emit/3 here"

    defp waiting(:classification),
      do: "Waiting for the predictions of a training (#{@how})."

    defp waiting(:regression),
      do: "Waiting for the numbers that a training predicts (#{@how})."

    defp waiting(:labels),
      do: "Waiting for the labels that a training predicts (#{@how})."

    defp waiting(:copies),
      do:
        "Waiting for the copies that a training makes (run.copies(...) in Python, " <>
          "predictions: in Tycho.Axon.attach/2)."

    defp waiting(_), do: waiting(:classification)

    @doc "An event other than predictions, before the first ones."
    def wait({:event, meta, pid, _}, ctx) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, follow, nil} ->
          assign(ctx, follow: follow)

        {:leave, follow, name} ->
          ctx |> assign(follow: follow, left: Follow.left_out(name, follow)) |> tell()

        {verdict, follow} ->
          before = ctx.assigns.sent.text

          text =
            cond do
              verdict != :keep -> nil
              meta.type == :done -> ended(meta[:run], before, ctx.assigns.sent.task)
              true -> before
            end

          ctx = ctx |> assign(follow: follow) |> says(text)
          if verdict != :keep, do: ctx |> assign(left: nil) |> tell(), else: tell(ctx)
      end
    end

    def wait({:finish, ref}, ctx) do
      Relay.finished(ref)
      ctx
    end

    # An error that was there says more.
    defp ended(run, nil, :copies),
      do:
        "#{run || "The training"} ended, and sent no copies of its rows (run.copies(...) in Python)."

    defp ended(run, nil, _task),
      do: "#{run || "The training"} ended, and sent no predictions (#{@how})."

    defp ended(_run, text, _task), do: text

    @doc "The predictions of an epoch."
    def take(module, ctx, meta, pid, event) do
      case Follow.event(ctx.assigns.follow, meta, pid) do
        {:leave, _, _} -> pass(module, ctx, {:event, meta, pid, nil})
        {_, follow} -> given(module, ctx, follow, meta, pid, event)
      end
    end

    defp given(module, ctx, follow, meta, pid, event) do
      given = Predictions.from_event!(event)
      s = ctx.assigns.sent
      shows = shows(given)
      message = {:event, meta, pid, if(given.task == :copies, do: given, else: given.outputs)}

      cond do
        s.waiting or shows != s.shows ->
          ctx
          |> restart(module, given, %{s | shows: shows, brought: brought(given), early: []})
          |> early(given, message)
          |> then(&pass(module, &1, message))

        # The same rows, and now what they are, or the names of the classes: with what was
        # known of them, and the epochs there were.
        Map.keys(brought(given)) -- Map.keys(s.brought) != [] ->
          brought = Map.merge(s.brought, brought(given))

          before =
            for {_, _, _, outputs} = m when outputs != nil <- earlier(s.early, message), do: m

          ctx
          |> restart(module, Map.merge(given, brought), %{s | brought: brought, early: before})
          |> early(Map.merge(given, brought), message)
          |> then(
            &Enum.reduce(Enum.reverse([message | before]), &1, fn m, c -> pass(module, c, m) end)
          )

        true ->
          ctx |> early(s.brought, message) |> then(&pass(module, &1, message))
      end
    rescue
      e ->
        text = "Epoch #{(meta[:epoch] || 0) + 1}: #{Exception.message(e)}"
        ctx = ctx |> assign(follow: follow) |> says(text) |> again(true)
        Assets.broadcast_event(ctx, "restart", payload(ctx))
        ctx
    end

    defp pass(module, ctx, message) do
      {:noreply, ctx} = module.handle_cast(message, ctx)
      ctx
    end

    # What the widget was set up with: the same rows of every epoch.
    defp shows(given),
      do: %{
        task: given.task,
        y: given.y && Nx.to_binary(given.y),
        index: given.index,
        k: if(given.task == :copies, do: given.copies.shape, else: columns(given))
      }

    defp columns(given), do: Nx.axis_size(given.outputs, 1)

    defp brought(given), do: for(k <- @once, given[k] != nil, into: %{}, do: {k, given[k]})

    # The first epochs of the training that `message` is of, the latest first, for the widget
    # that starts again when the rows come. Past @early of them none are kept, only the last
    # one's own message without its outputs: some of the epochs would pass for all.
    defp early(ctx, brought, {:event, meta, pid, _} = message) do
      s = ctx.assigns.sent

      early =
        cond do
          brought[:inputs] != nil or brought[:texts] != nil -> []
          match?([{_, _, _, nil}], earlier(s.early, message)) -> [{:event, meta, pid, nil}]
          length(earlier(s.early, message)) == @early -> [{:event, meta, pid, nil}]
          true -> [message | earlier(s.early, message)]
        end

      assign(ctx, sent: %{s | early: early})
    end

    defp earlier(early, {:event, meta, pid, _}) do
      Enum.filter(early, fn {:event, m, p, _} ->
        p == pid and m[:run] == meta[:run] and is_integer(m[:epoch]) and
          is_integer(meta[:epoch]) and m[:epoch] < meta[:epoch]
      end)
    end

    defp restart(ctx, module, given, sent) do
      %{sent: s, follow: follow, left: left} = ctx.assigns
      fits!(module, s.task, given.task)
      model = %Predictions.Sent{task: given.task, outputs: columns(given)}
      {x, opts} = Predictions.rows(given, s.opts)
      setup = module.setup(model, x, given.y, opts)
      {:ok, ctx} = module.init(setup, ctx)
      ctx = ctx |> assign(sent: %{sent | text: nil}, follow: follow, left: left) |> again(false)
      {:ok, payload, ctx} = module.handle_connect(ctx)
      Assets.broadcast_event(ctx, "restart", payload)
      ctx
    end

    defp fits!(_module, task, task), do: :ok

    defp fits!(module, _, :copies),
      do:
        raise(
          ArgumentError,
          "these are the copies that a model makes of its input, and #{inspect(module)} takes " <>
            "answers: see Tycho.Kino.Anomaly"
        )

    defp fits!(module, :copies, _task),
      do:
        raise(
          ArgumentError,
          "these are answers, and #{inspect(module)} takes the copies that a model makes of its " <>
            "input (run.copies in Python)"
        )

    defp fits!(module, _, :labels),
      do:
        raise(
          ArgumentError,
          "these are several labels a row, and #{inspect(module)} takes one answer for each: " <>
            "see Tycho.Kino.Labels"
        )

    defp fits!(module, :labels, _task),
      do:
        raise(
          ArgumentError,
          "these are one answer for each row, and #{inspect(module)} takes several labels: see " <>
            "Tycho.Kino.Confusion, or Tycho.Kino.Regression for numbers"
        )

    defp fits!(_module, :any, _task), do: :ok

    defp fits!(module, :classification, :regression),
      do:
        raise(
          ArgumentError,
          "these are numbers (values=), and #{inspect(module)} is of classes: see " <>
            "Tycho.Kino.Regression"
        )

    defp fits!(module, :regression, :classification),
      do:
        raise(
          ArgumentError,
          "these are probabilities of classes, and #{inspect(module)} is of numbers: see " <>
            "Tycho.Kino.Confusion"
        )

    defp again(ctx, waiting) do
      s = ctx.assigns.sent
      assign(ctx, sent: %{s | waiting: waiting, times: s.times + 1})
    end

    defp says(ctx, text), do: assign(ctx, sent: %{ctx.assigns.sent | text: text})

    defp tell(ctx) do
      Assets.broadcast_event(ctx, "waiting", payload(ctx))
      ctx
    end

    defp assign(ctx, assigns), do: Kino.JS.Live.Context.assign(ctx, assigns)
  end
end
