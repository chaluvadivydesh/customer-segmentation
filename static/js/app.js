document.addEventListener('DOMContentLoaded', () => {
  const EXCHANGE_RATE = 83000; // Approximate INR to USD conversion for the model's k$ scale.

  const attachFormHandlers = () => {
    const form = document.querySelector('form');
    if (!form) return;

    const submitButton = form.querySelector('button[type="submit"]');
    const resetButton = form.querySelector('button[type="reset"]');
    const annualIncomeInput = document.getElementById('annual_income_rupees');
    const annualIncomeHidden = document.getElementById('annual_income_hidden');
    const loadingState = document.querySelector('[data-loading-state]');

    if (annualIncomeInput && annualIncomeHidden) {
      annualIncomeInput.addEventListener('input', () => {
        const rawValue = parseFloat(annualIncomeInput.value);
        annualIncomeHidden.value = Number.isFinite(rawValue) && rawValue >= 0
          ? (rawValue / EXCHANGE_RATE).toFixed(6)
          : '';
      });
    }

    form.addEventListener('submit', async (event) => {
      event.preventDefault();

      if (!form.checkValidity()) {
        form.reportValidity();
        return;
      }

      if (annualIncomeInput && annualIncomeHidden) {
        const rawValue = parseFloat(annualIncomeInput.value);
        annualIncomeHidden.value = Number.isFinite(rawValue) && rawValue >= 0
          ? (rawValue / EXCHANGE_RATE).toFixed(6)
          : '';
      }

      if (submitButton) {
        submitButton.disabled = true;
        submitButton.innerHTML = '<span class="me-2"><i class="fas fa-spinner fa-spin"></i></span>Analyzing...';
      }

      if (resetButton) {
        resetButton.disabled = true;
      }

      if (loadingState) {
        loadingState.classList.remove('d-none');
      }

      sessionStorage.setItem('scrollToResult', '1');

      const formData = new FormData(form);

      try {
        const response = await fetch(window.location.pathname, {
          method: 'POST',
          body: formData,
          headers: {
            'X-Requested-With': 'XMLHttpRequest'
          }
        });

        if (!response.ok) {
          throw new Error('Prediction request failed');
        }

        const html = await response.text();
        const parser = new DOMParser();
        const doc = parser.parseFromString(html, 'text/html');
        const newShell = doc.querySelector('.page-shell');
        const newFooter = doc.querySelector('.page-footer');
        const currentShell = document.querySelector('.page-shell');
        const currentFooter = document.querySelector('.page-footer');

        if (currentShell && newShell) {
          currentShell.innerHTML = newShell.innerHTML;
        }

        if (currentFooter && newFooter) {
          currentFooter.innerHTML = newFooter.innerHTML;
        }

        attachFormHandlers();
        const shouldScroll = sessionStorage.getItem('scrollToResult') === '1';
        if (shouldScroll) {
          requestAnimationFrame(() => {
            const target = document.getElementById('prediction-result-panel');
            if (target) {
              const rect = target.getBoundingClientRect();
              const isVisible = rect.top < window.innerHeight && rect.bottom > 0;
              if (!isVisible || window.scrollY > rect.top) {
                target.scrollIntoView({ behavior: 'smooth', block: 'start' });
              }
            }
          });
        }
      } catch (error) {
        console.error(error);
      } finally {
        sessionStorage.removeItem('scrollToResult');
      }
    });

    form.addEventListener('reset', () => {
      if (annualIncomeInput) {
        annualIncomeInput.value = '';
      }

      if (annualIncomeHidden) {
        annualIncomeHidden.value = '';
      }
    });
  };

  attachFormHandlers();
});
