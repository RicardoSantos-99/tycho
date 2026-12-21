defmodule Tycho.ReplacedTest do
  use ExUnit.Case, async: false
  import Kino.Test

  setup :configure_livebook_bridge

  test "listen/3 tells the listener whose place is taken, and only that one" do
    me = self()

    listen =
      &Tycho.listen(:replaced_test, fn _, _ -> :ok end, [replaced: fn -> send(me, &1) end] ++ &2)

    listen.(:all, [])
    listen.(:a, run: "a")
    refute_received _
    listen.(:a2, run: :a)
    assert_received :a
    refute_received _
    Tycho.stop(:replaced_test)
    refute_received _
  end

  test "a replaced widget says so, to the pages open now and to those that open later" do
    old = Tycho.Kino.Progress.new(id: :replaced_widget)
    connect(old)
    refute_receive {:event, "tycho_replaced", _, _}, 50

    new = Tycho.Kino.Progress.new(id: :replaced_widget)
    assert_broadcast_event(old, "tycho_replaced", text)
    assert text =~ "id: :second"

    # A page that opens after it was replaced.
    connect(old)
    assert_broadcast_event(old, "tycho_replaced", ^text)

    connect(new)
    refute_receive {:runtime_broadcast, "js_live", _, {:event, "tycho_replaced", _, _}}, 50

    # A widget with messages of its own still takes them, and one per run is no takeover.
    a = Tycho.Kino.Progress.new(id: :replaced_widget, run: "a")
    connect(a)
    refute_receive {:runtime_broadcast, "js_live", _, {:event, "tycho_replaced", _, _}}, 50
    Tycho.stop(:replaced_widget)
  end

  # Livebook drops the events that come to a page before the state of the widget.
  test "in the first seconds of a page the events also go straight to it" do
    w = Tycho.Kino.Progress.new(id: :opening_widget, run: "o")
    emit = &Tycho.emit(%{"loss" => 1.0}, %{type: :step, run: "o", epoch: 0, step: &1})
    ref = w.ref

    # Nobody there.
    emit.(1)
    assert_broadcast_event(w, "state", %{step: 1})
    refute_receive {:event, "state", _, _}, 50

    connect(w)
    emit.(2)
    assert_broadcast_event(w, "state", %{step: 2})
    assert_receive {:event, "state", %{step: 2}, %{ref: ^ref}}

    # Some seconds later the broadcast is enough.
    :sys.replace_state(w.pid, fn state ->
      update_in(state.ctx.assigns.tycho_opening, fn opening ->
        Map.new(opening, fn {client, until} -> {client, until - 60_000} end)
      end)
    end)

    emit.(3)
    assert_broadcast_event(w, "state", %{step: 3})
    refute_receive {:event, "state", %{step: 3}, _}, 50
    Tycho.stop(:opening_widget)
  end

  test "Curves, drawn by Kino.VegaLite, says it under its chart" do
    frame = Kino.Frame.new(placeholder: false)
    Tycho.Kino.Curves.replaced(frame)
    assert [%Kino.Markdown{}] = Kino.Frame.get_items(frame)
    Tycho.Kino.Curves.replaced(%{frame | pid: spawn(fn -> :ok end)})
  end
end
