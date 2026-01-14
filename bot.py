import asyncio
import re

from aiogram import Bot, Dispatcher
from aiogram.filters import CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import Message, FSInputFile

from config import BOT_TOKEN
from src.data import load_prices
from src.plot import plot_forecast
from src.model_wrappers import run_ridge, run_arima, run_lstm
from src.model_selector import select_best_model
from src.recommendations import simulate_strategy
from src.logger import log_request


class Form(StatesGroup):
    ticker = State()
    amount = State()


TICKER_RE = re.compile(r"^[A-Z0-9.\-]{1,10}$")


def parse_amount(text: str) -> float | None:
    text = text.strip().replace(" ", "").replace(",", ".")
    try:
        value = float(text)
        return value if value > 0 else None
    except ValueError:
        return None


async def start_handler(message: Message, state: FSMContext):
    await state.clear()
    await message.answer("Введите тикер компании (например: AAPL, MSFT):")
    await state.set_state(Form.ticker)


async def ticker_handler(message: Message, state: FSMContext):
    ticker = message.text.strip().upper()

    if not TICKER_RE.match(ticker):
        await message.answer(
            "Некорректный тикер.\n"
            "Введите тикер ещё раз:"
        )
        return

    await state.update_data(ticker=ticker)
    await message.answer("Введите сумму для условной инвестиции в долларах США:")
    await state.set_state(Form.amount)


async def amount_handler(message: Message, state: FSMContext):
    amount = parse_amount(message.text)

    if amount is None:
        await message.answer(
            "Некорректная сумма.\n"
            "Введите сумму ещё раз:"
        )
        return

    data = await state.get_data()
    ticker = data["ticker"]

    await message.answer("Выполняется анализ и выбор лучшей модели...")

    try:
        prices = load_prices(ticker)
    except Exception as e:
        await message.answer(f"Ошибка загрузки данных: {e}")
        await state.clear()
        return

    results = [
        run_ridge(prices),
        run_arima(prices),
        run_lstm(prices),
    ]

    best = select_best_model(results)

    forecast_30 = best.forecast_30

    strategy = simulate_strategy(
        forecast=forecast_30,
        investment=amount
    )

    profit = strategy["profit"]

    if profit > 0:
        rec_text = "Рекомендация: возможен рост при активной торговле."
    else:
        rec_text = "Рекомендация: стратегия не показала роста."

    log_request(
        user_id=message.from_user.id,
        ticker=ticker,
        amount=amount,
        model_name=best.name,
        rmse=best.rmse,
        profit=profit
    )

    plot_path = f"{ticker}_forecast.png"
    plot_forecast(
        history=prices,
        forecast=forecast_30,
        title=f"{ticker} — прогноз на 30 дней",
        path=plot_path
    )

    current_price = prices.iloc[-1]
    final_price = forecast_30[-1]
    delta_pct = (final_price - current_price) / current_price * 100


    text = (
        f"{ticker} — прогноз на 30 дней\n\n"
        f"Текущая цена: {current_price:.2f}\n"
        f"Цена через 30 дней: {final_price:.2f}\n"
        f"Изменение: {delta_pct:+.2f}%\n\n"
        f"Лучшая модель: {best.name}\n"
        f"RMSE: {best.rmse:.3f}\n\n"
        f"Условная прибыль: {profit:+.2f}\n"
        f"{rec_text}"
    )

    photo = FSInputFile(plot_path)
    await message.answer_photo(photo=photo, caption=text)

    await state.clear()


async def main():
    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()

    dp.message.register(start_handler, CommandStart())
    dp.message.register(ticker_handler, Form.ticker)
    dp.message.register(amount_handler, Form.amount)

    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
