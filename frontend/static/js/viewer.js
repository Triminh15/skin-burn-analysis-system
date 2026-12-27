/**
 * BurnScan - Medical Stage & Results Viewer Module (Step 4)
 * Trực quan hóa hình ảnh y khoa, thanh trượt so sánh & kết quả lâm sàng
 */

class ResultsViewer {
  /**
   * Cập nhật vị trí thanh trượt chia đôi Split Slider
   */
  static onSplitSliderChange(val) {
    const pane = document.getElementById('slider-mask-pane');
    const divider = document.getElementById('slider-divider');
    const pct = Math.max(0, Math.min(100, Number(val) || 0));
    if (pane && divider) {
      pane.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
      divider.style.left = `${pct}%`;
    }
  }

  /**
   * Chuyển đổi các chế độ xem hiển thị trên Viewport
   * (split, overlay, contours, roi, orig, uncertainty)
   */
  static setDisplayMode(mode) {
    const splitCont = document.getElementById('mode-split-container');
    const staticImg = document.getElementById('img-static-viewer');
    const captionEl = document.getElementById('viewer-bottom-caption');
    const emptyNotice = document.getElementById('viewer-empty-burn-notice');
    const emptyText = document.getElementById('viewer-empty-burn-text');
    const data = appState.activeSessionData || {};
    const imgs = data.images || {};
    const noBurn = Boolean(data.classification?.no_burn_detected) || ((data.metrics?.burn_pixels || 0) === 0);

    document.querySelectorAll('#viewer-container button').forEach(b => {
      b.classList.remove('bg-white/25', 'text-white', 'font-semibold');
      b.classList.add('text-white/70', 'font-medium');
    });
    const activeBtn = document.getElementById(`btn-mode-${mode}`);
    if (activeBtn) {
      activeBtn.classList.remove('text-white/70', 'font-medium');
      activeBtn.classList.add('bg-white/25', 'text-white', 'font-semibold');
    }

    const captions = {
      split: 'Thanh trượt: Trái = Vùng bỏng AI khoanh · Phải = Ảnh gốc (kéo để đối chiếu)',
      overlay: 'Phủ màu đỏ: Vùng tổn thương bỏng được hệ thống AI khoanh tự động',
      contours: 'Đường viền 3 lớp: Xanh lam = Vùng da bộ phận · Vàng = Vết bỏng · Xanh lá = Vùng cắt đánh giá',
      roi: 'Ảnh cận cảnh vùng tổn thương đã cắt chuẩn hóa (kèm 15% da lành xung quanh)',
      orig: 'Ảnh đầu vào gốc chưa qua lớp phủ phân đoạn',
      uncertainty: 'Bản đồ nhiệt Bất định Biên: Vùng đỏ/vàng = đường viền mờ AI có độ bất đồng cao',
    };
    if (captionEl) captionEl.innerText = captions[mode] || captions.split;

    if (emptyNotice) {
      if (noBurn && (mode === 'overlay' || mode === 'uncertainty' || mode === 'roi')) {
        if (emptyText) {
          emptyText.innerText = mode === 'uncertainty'
            ? 'Không có vùng bỏng (0 px) — bản đồ bất định biên trống.'
            : (mode === 'roi'
              ? 'Không phát hiện vùng bỏng (0 px) — không trích xuất ROI bệnh lý.'
              : 'Không phát hiện vùng bỏng (0 px) để hiển thị lớp phủ màu đỏ.');
        }
        emptyNotice.classList.remove('hidden');
      } else {
        emptyNotice.classList.add('hidden');
      }
    }

    if (mode === 'split') {
      splitCont?.classList.remove('hidden');
      staticImg?.classList.add('hidden');
    } else {
      splitCont?.classList.add('hidden');
      staticImg?.classList.remove('hidden');
      if (mode === 'overlay') staticImg.src = imgs.overlay || imgs.original;
      else if (mode === 'contours') staticImg.src = imgs.contours || imgs.original;
      else if (mode === 'roi') staticImg.src = imgs.roi || imgs.original;
      else if (mode === 'uncertainty') staticImg.src = imgs.uncertainty_heatmap || imgs.overlay || imgs.original;
      else if (mode === 'orig') staticImg.src = imgs.original;
    }
  }

  /**
   * Chuyển tab trong màn hình Kết quả (5 tabs Apple HIG)
   */
  static switchResultTab(tabName) {
    document.querySelectorAll('.res-tab-btn').forEach(b => {
      b.className = 'res-tab-btn flex-1 py-2 px-3 rounded-lg text-gray-600 hover:text-black font-medium text-[13px] text-center transition-all whitespace-nowrap';
    });
    document.querySelectorAll('.res-tab-content').forEach(c => c.classList.add('hidden'));

    const activeBtn = document.getElementById(`tab-btn-${tabName === 'segmentation' ? 'seg' : tabName}`);
    if (activeBtn) {
      activeBtn.className = 'res-tab-btn active flex-1 py-2 px-3 rounded-lg bg-white text-black font-semibold text-[13px] shadow-xs text-center transition-all whitespace-nowrap';
    }

    const activeContent = document.getElementById(`res-tab-${tabName}`);
    if (activeContent) activeContent.classList.remove('hidden');
  }

  /**
   * Đổ dữ liệu phân tích từ Backend lên toàn bộ giao diện Bước 4
   */
  static populateResults(data) {
    const p = data.patient || {};
    const m = data.metrics || {};
    const c = data.classification || {};
    const imgs = data.images || {};
    const pk = m.parkland_plan || null;

    // Hàm định dạng % TBSA chuẩn chữ số có nghĩa (tránh 0.03% bị làm tròn thành 0.0%)
    const formatTBSA = (val) => {
      const num = Number(val) || 0.0;
      if (num === 0) return '0,0';
      if (num < 0.01) return num.toFixed(3).replace('.', ',');
      if (num < 1.0) return num.toFixed(2).replace('.', ',');
      return num.toFixed(1).replace('.', ',');
    };

    // 1. Tóm tắt bệnh nhân trên Header
    const nameEl = document.getElementById('res-patient-name');
    const metaEl = document.getElementById('res-patient-meta');
    const codeEl = document.getElementById('res-session-code');
    const timeEl = document.getElementById('res-timestamp');

    if (nameEl) nameEl.innerText = p.name || 'Bệnh nhân vãng lai';
    const heightPart = p.height_cm ? ` · ${p.height_cm} cm` : '';
    if (metaEl) metaEl.innerText = `${p.gender || 'Nam'} · ${p.age || 30} tuổi${heightPart} · ${p.weight_kg || 65} kg`;
    if (codeEl) codeEl.innerText = data.session_id || 'BS-2024';
    if (timeEl && data.created_at) timeEl.innerText = data.created_at;

    // 2. Huy hiệu cấp độ bỏng & Mô tả bệnh học (xử lý riêng ca 0 px / Không phát hiện vết bỏng)
    const noBurn = Boolean(c.no_burn_detected) || ((m.burn_pixels || 0) === 0);
    const deg = noBurn ? 'Không phát hiện vết bỏng' : (c.predicted_degree || 'Độ 1');
    const degBadge = document.getElementById('badge-burn-degree-header');
    const degHero = document.getElementById('badge-degree-hero');
    const degTitle = document.getElementById('card-degree-title');
    const pathHeading = document.getElementById('text-pathology-heading');
    const pathDetail = document.getElementById('text-pathology-detail');
    const doctorNote = document.getElementById('text-doctor-note');
    const healTime = document.getElementById('text-healing-time');
    const scarRisk = document.getElementById('text-scar-risk');
    const painLevel = document.getElementById('text-pain-level');
    const viewerStatusEl = document.getElementById('badge-viewer-status');
    const viewerStatusPill = document.getElementById('badge-viewer-status-pill');

    if (degBadge) degBadge.innerText = deg;
    if (degTitle) degTitle.innerText = deg;

    if (noBurn) {
      if (degBadge) degBadge.className = 'px-2.5 py-0.5 rounded-full text-[12px] font-bold bg-slate-100 text-slate-700 border border-slate-300';
      if (degHero) {
        degHero.className = 'w-14 h-14 rounded-2xl bg-slate-100 text-slate-600 flex items-center justify-center font-bold text-[20px] shadow-xs';
        degHero.innerText = '0';
      }
      if (pathHeading) pathHeading.innerText = 'Không ghi nhận tổn thương bỏng:';
      if (pathDetail) pathDetail.innerText = 'Hệ thống không phát hiện vùng tổn thương bỏng nào trên ảnh (0 px). Ảnh đầu vào có thể là da lành hoặc ảnh ngoài phạm vi bỏng.';
      if (doctorNote) doctorNote.innerText = 'Không áp dụng phác đồ dùng thuốc bỏng. Nếu có tổn thương da khác hoặc vết bỏng bị khuất sáng, hãy chụp lại rõ nét hoặc thăm khám trực tiếp bác sĩ.';
      if (healTime) healTime.innerText = 'Không áp dụng';
      if (scarRisk) scarRisk.innerText = 'Không có tổn thương bỏng';
      if (painLevel) painLevel.innerText = 'Không áp dụng';
      if (viewerStatusEl) viewerStatusEl.innerText = 'Không phát hiện bỏng';
      if (viewerStatusPill) viewerStatusPill.className = 'px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-slate-100 text-slate-700 border border-slate-300 inline-flex items-center gap-1';
    } else if (deg.includes('Độ 1') || deg.includes('Superficial')) {
      if (degBadge) degBadge.className = 'px-2.5 py-0.5 rounded-full text-[12px] font-bold bg-green-100 text-green-800 border border-green-300';
      if (degHero) {
        degHero.className = 'w-14 h-14 rounded-2xl bg-green-100 text-green-700 flex items-center justify-center font-bold text-[22px] shadow-xs';
        degHero.innerText = 'I';
      }
      if (pathHeading) pathHeading.innerText = 'Tổn thương lớp thượng bì (Epidermis):';
      if (pathDetail) pathDetail.innerText = 'Tổn thương nông tầng thượng bì. Da đỏ xung huyết, khô, không có bọng nước, đau rát nhẹ, tự lành sau 3 - 6 ngày không để lại sẹo.';
      if (doctorNote) doctorNote.innerText = 'Làm mát nhẹ bằng nước sạch 15 - 20°C, thoa gel làm dịu/dưỡng ẩm (Hydrogel hoặc Panthenol). Không cần bôi kháng sinh hay băng ép.';
      if (healTime) healTime.innerText = '3 - 6 ngày';
      if (scarRisk) scarRisk.innerText = 'Không để lại sẹo';
      if (painLevel) painLevel.innerText = 'Rát nhẹ, châm chích';
    } else if (deg.includes('Độ 2') || deg.includes('Partial')) {
      if (degBadge) degBadge.className = 'px-2.5 py-0.5 rounded-full text-[12px] font-bold bg-orange-100 text-orange-800 border border-orange-300';
      if (degHero) {
        degHero.className = 'w-14 h-14 rounded-2xl bg-orange-100 text-orange-600 flex items-center justify-center font-bold text-[22px] shadow-xs';
        degHero.innerText = 'II';
      }
      if (pathHeading) pathHeading.innerText = 'Tổn thương lớp trung bì (Dermis):';
      if (pathDetail) pathDetail.innerText = 'Tổn thương lớp trung bì với nhiều bọng nước chứa dịch trong/vàng chanh. Nền vết bỏng hồng ướt, tăng cảm giác đau buốt dữ dội khi tiếp xúc.';
      if (doctorNote) doctorNote.innerText = 'Bảo tồn nguyên vẹn bọng nước nhỏ (< 2 - 3 cm). Rửa NaCl 0.9%, thoa Silver Sulfadiazine 1% (theo chỉ định) và phủ gạc vô khuẩn chống dính.';
      if (healTime) healTime.innerText = '10 - 21 ngày';
      if (scarRisk) scarRisk.innerText = 'Trung bình (Nguy cơ sẹo nếu nhiễm trùng)';
      if (painLevel) painLevel.innerText = 'Đau buốt dữ dội';
    } else {
      if (degBadge) degBadge.className = 'px-2.5 py-0.5 rounded-full text-[12px] font-bold bg-red-100 text-red-800 border border-red-300';
      if (degHero) {
        degHero.className = 'w-14 h-14 rounded-2xl bg-red-100 text-red-600 flex items-center justify-center font-bold text-[22px] shadow-xs';
        degHero.innerText = 'III';
      }
      if (pathHeading) pathHeading.innerText = 'Tổn thương toàn bộ độ dày da & hạ bì:';
      if (pathDetail) pathDetail.innerText = 'Hủy hoại toàn bộ lớp biểu bì, trung bì và hạ bì. Bề mặt da khô cứng màu trắng bệch hoặc cháy đen hoại tử. Mất cảm giác đau tại tâm tổn thương do đầu dây thần kinh bị hủy hoại.';
      if (doctorNote) doctorNote.innerText = 'Bắt buộc chuyển cơ sở chuyên khoa bỏng ở mọi diện tích. Tuyệt đối không tự bôi thuốc tại nhà; che phủ vô trùng tạm thời để bác sĩ cắt lọc hoại tử và tiêm phòng uốn ván.';
      if (healTime) healTime.innerText = '> 1 - 2 tháng (Cần ghép da)';
      if (scarRisk) scarRisk.innerText = 'Rất cao (Sẹo lồi & co kéo biến dạng)';
      if (painLevel) painLevel.innerText = 'Mất cảm giác đau (Gây sốc bỏng)';
    }

    if (!noBurn && viewerStatusEl) {
      const isAbst = Boolean(c.is_abstaining);
      viewerStatusEl.innerText = isAbst ? 'Cần bác sĩ xác nhận (ABSTAIN)' : 'Đạt chuẩn an toàn AI';
      if (viewerStatusPill) {
        viewerStatusPill.className = isAbst
          ? 'px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-amber-100 text-amber-800 border border-amber-300 inline-flex items-center gap-1'
          : 'px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-100 text-emerald-800 border border-emerald-200 inline-flex items-center gap-1';
      }
    }

    // 3. Cảnh báo cấp cứu Triage
    const urgentBanner = document.getElementById('urgent-triage-banner');
    const urgentTitle = document.getElementById('urgent-triage-title');
    const urgentDesc = document.getElementById('urgent-triage-desc');
    const isDegree3 = (!noBurn) && (deg.includes('Độ 3') || deg.includes('Full Thickness'));
    const isShockRisk = (!noBurn) && ((m.estimated_tbsa_pct >= 10.0) || (pk && pk.urgent_triage));

    if (urgentBanner) {
      if (noBurn) {
        urgentBanner.className = 'rounded-2xl bg-slate-50 border border-slate-300 p-4 shadow-xs';
        if (urgentTitle) urgentTitle.innerText = 'KHÔNG PHÁT HIỆN VẾT BỎNG TRÊN ẢNH ĐẦU VÀO (0 px)';
        if (urgentDesc) urgentDesc.innerText = c.abstain_message || 'Hệ thống không phát hiện vùng tổn thương bỏng nào trên ảnh. Ảnh có thể là da lành hoặc ngoài phạm vi bỏng. Hệ thống đã dừng phân loại độ sâu và không tính phác đồ truyền dịch.';
        urgentBanner.classList.remove('hidden');
      } else if (isShockRisk) {
        urgentBanner.className = 'rounded-2xl bg-red-50 border border-red-200 p-4 shadow-xs';
        if (urgentTitle) urgentTitle.innerText = 'CẢNH BÁO TRIAGE: NGUY CƠ SỐC BỎNG & CHỈ ĐỊNH BÙ DỊCH KHẨN CẤP';
        if (urgentDesc) urgentDesc.innerText = `Diện tích tổn thương đạt ${formatTBSA(m.estimated_tbsa_pct)}% TBSA. Cần thiết lập ngay 2 đường truyền tĩnh mạch lớn Ringer Lactate, đặt ống thông tiểu theo dõi và chuẩn bị chuyển viện chuyên khoa Bỏng.`;
        urgentBanner.classList.remove('hidden');
      } else if (isDegree3) {
        urgentBanner.className = 'rounded-2xl bg-amber-50 border border-amber-300 p-4 shadow-xs';
        if (urgentTitle) urgentTitle.innerText = 'CẢNH BÁO LÂM SÀNG: TỔN THƯƠNG HOẠI TỬ ĐỘ 3 (CẦN XỬ TRÍ NGOẠI KHOA)';
        if (urgentDesc) urgentDesc.innerText = `Diện tích tổn thương nhỏ (${formatTBSA(m.estimated_tbsa_pct)}% TBSA) nên KHÔNG CẦN truyền dịch chống sốc. Tuy nhiên, vì là Bỏng Độ 3 (hoại tử mô sâu), bệnh nhân bắt buộc phải đến cơ sở y tế để bác sĩ cắt lọc mô chết (Debridement) và tiêm phòng uốn ván.`;
        urgentBanner.classList.remove('hidden');
      } else {
        urgentBanner.classList.add('hidden');
      }
    }

    // 4. Tab 1 - Phân đoạn ảnh & Thước đo định lượng
    const origImg = document.getElementById('img-slider-orig');
    const overlayImg = document.getElementById('img-slider-overlay');
    const staticImg = document.getElementById('img-static-viewer');

    if (origImg) origImg.src = imgs.original || '';
    if (overlayImg) overlayImg.src = imgs.overlay || imgs.original || '';
    if (staticImg) staticImg.src = imgs.overlay || '';
    this.onSplitSliderChange(50);

    const burnPxEl = document.getElementById('metric-burn-pixels');
    const frameRatioEl = document.getElementById('metric-frame-ratio');
    const burnSkinRatioEl = document.getElementById('metric-burn-skin-ratio');
    const skinInFrameHintEl = document.getElementById('metric-skin-in-frame-hint');
    const calibHintEl = document.getElementById('metric-calib-hint');
    const areaCm2El = document.getElementById('metric-area-cm2');
    const tbsaPctEl = document.getElementById('metric-tbsa-pct');
    const tbsaFormulaEl = document.getElementById('metric-tbsa-formula');
    const resDimEl = document.getElementById('viewer-res-dim');
    const calibBadgeEl = document.getElementById('badge-calib-mode');
    const framingWarnBox = document.getElementById('box-framing-warning');
    const framingWarnText = document.getElementById('text-framing-warning');

    if (resDimEl && m.image_dimensions) {
      resDimEl.innerText = `${m.image_dimensions.replace('x', ' × ')} px`;
    }
    if (calibBadgeEl) {
      calibBadgeEl.innerText = m.calibration_mode === 'ruler' ? 'Thước chuẩn px/cm' : (m.atlas_method || 'Rule of Nines AI');
    }

    const pctFrame = Number(m.pct_frame_area || 0);
    const pctBurnSkin = Number(m.pct_burn_of_skin !== undefined ? m.pct_burn_of_skin : pctFrame);
    const pctSkinFrame = Number(m.pct_skin_in_frame !== undefined ? m.pct_skin_in_frame : 100);

    if (burnPxEl) burnPxEl.innerText = `${(m.burn_pixels || 0).toLocaleString()} px`;
    if (frameRatioEl) frameRatioEl.innerText = `${pctFrame.toFixed(1).replace('.', ',')} %`;
    if (burnSkinRatioEl) burnSkinRatioEl.innerText = `${pctBurnSkin.toFixed(1).replace('.', ',')} %`;
    if (skinInFrameHintEl) {
      skinInFrameHintEl.innerText = pctSkinFrame < 98.0
        ? `Đã tách phông nền (Vùng da chiếm ${pctSkinFrame.toFixed(1).replace('.', ',')}% ảnh)`
        : 'Vùng da chiếm trọn khung hình ảnh';
    }

    const rowBurnSkin = document.getElementById('row-metric-burn-skin');
    const rowAreaCm2 = document.getElementById('row-metric-area-cm2');
    const isRulerMode = (m.calibration_mode === 'ruler' && Boolean(m.area_cm2));

    if (isRulerMode) {
      rowBurnSkin?.classList.add('hidden');
      rowAreaCm2?.classList.remove('hidden');
      if (areaCm2El) {
        const sideEq = Math.sqrt(Number(m.area_cm2)).toFixed(1).replace('.', ',');
        const bsaCm2 = m.bsa_cm2 ? Math.round(Number(m.bsa_cm2)).toLocaleString() : '17.000';
        areaCm2El.innerText = `${Number(m.area_cm2).toFixed(1).replace('.', ',')} cm²`;
        if (calibHintEl) {
          calibHintEl.innerText = `Cỡ ~${sideEq}×${sideEq} cm · Tổng da cơ thể (BSA): ${bsaCm2} cm²`;
        }
      }
    } else {
      rowBurnSkin?.classList.remove('hidden');
      rowAreaCm2?.classList.add('hidden');
    }

    if (tbsaPctEl) tbsaPctEl.innerText = `${formatTBSA(m.estimated_tbsa_pct)} %`;

    const regionInfo = BODY_PARTS[m.body_part] || {
      name: m.body_part_name || m.body_part,
      pct: m.region_weight_pct || 9.0
    };
    const regWeight = m.region_weight_pct !== undefined ? m.region_weight_pct : regionInfo.pct;
    const regName = m.body_part_name || regionInfo.name;
    const regCov = Number(m.region_coverage || 1.0);

    const partNameEl = document.getElementById('metric-body-part-name');
    const regionTitleEl = document.getElementById('card-region-title');
    const regionMaxEl = document.getElementById('card-region-max-tbsa');

    if (m.calibration_mode === 'ruler' && m.area_cm2) {
      const bsaM2 = m.bsa_cm2 ? (Number(m.bsa_cm2) / 10000.0).toFixed(2).replace('.', ',') : '1,70';
      if (partNameEl) partNameEl.innerText = 'Theo Thước chuẩn Vật lý & BSA Mosteller';
      if (tbsaFormulaEl) {
        tbsaFormulaEl.innerText = m.formula_summary || `${Number(m.area_cm2).toFixed(1).replace('.', ',')} cm² / BSA (${bsaM2} m²) = ${formatTBSA(m.estimated_tbsa_pct)}% TBSA`;
      }
      if (regionTitleEl) regionTitleEl.innerText = 'Phương pháp: Đo trực tiếp bằng Thước chuẩn';
      if (regionMaxEl) regionMaxEl.innerText = `BSA: ${bsaM2} m²`;
    } else {
      if (partNameEl) partNameEl.innerText = `${m.atlas_method || 'Luật số 9'} (${regName}: ${regWeight}%)`;
      if (tbsaFormulaEl) {
        tbsaFormulaEl.innerText = m.formula_summary || `${pctBurnSkin.toFixed(1).replace('.', ',')}% vùng da × ${regWeight}%${regCov < 0.99 ? ` × ${Math.round(regCov * 100)}%` : ''} = ${formatTBSA(m.estimated_tbsa_pct)}% TBSA`;
      }
      if (regionTitleEl) regionTitleEl.innerText = `Vùng giải phẫu: ${regName}`;
      if (regionMaxEl) regionMaxEl.innerText = `Trần ${regWeight}% TBSA`;
    }

    if (framingWarnBox && framingWarnText) {
      if (m.framing_warning) {
        framingWarnText.innerText = m.framing_warning;
        framingWarnBox.classList.remove('hidden');
      } else {
        framingWarnBox.classList.add('hidden');
      }
    }

    // Hiển thị Khoảng tin cậy 5-Fold Spatial Uncertainty & Cảnh báo ranh giới 10% TBSA
    const tbsaIntervalArr = Array.isArray(m.tbsa_interval_pct) ? m.tbsa_interval_pct : null;
    const tbsaLowVal = tbsaIntervalArr ? tbsaIntervalArr[0] : null;
    const tbsaHighVal = tbsaIntervalArr ? tbsaIntervalArr[1] : null;
    const tbsaIntervalEl = document.getElementById('metric-tbsa-interval');
    const borderWarnBox = document.getElementById('box-borderline-10pct-warning');
    const borderWarnText = document.getElementById('text-borderline-10pct-warning');
    if (tbsaIntervalEl) {
      if (!noBurn && tbsaLowVal !== null && tbsaHighVal !== null) {
        const entVal = m.boundary_entropy !== undefined ? ` · Entropy biên: ${Number(m.boundary_entropy).toFixed(3)}` : '';
        tbsaIntervalEl.innerText = `Khoảng tin cậy 5-Fold: [${formatTBSA(tbsaLowVal)}% – ${formatTBSA(tbsaHighVal)}%]${entVal}`;
        tbsaIntervalEl.classList.remove('hidden');
      } else {
        tbsaIntervalEl.classList.add('hidden');
      }
    }
    if (borderWarnBox && borderWarnText) {
      const isBorderline = Boolean(m.borderline_10pct_warning || (pk && pk.borderline_10pct_warning));
      if (!noBurn && isBorderline) {
        borderWarnText.innerText = `CẢNH BÁO RANH GIỚI SỐC 10% TBSA: Khoảng bất định 5-Fold [${formatTBSA(tbsaLowVal)}% – ${formatTBSA(tbsaHighVal)}%] cắt ngang ngưỡng chỉ định truyền dịch 10% TBSA. Cần bác sĩ đo lại trực tiếp trước khi quyết định phác đồ truyền dịch!`;
        borderWarnBox.classList.remove('hidden');
      } else {
        borderWarnBox.classList.add('hidden');
      }
    }

    // 5. Tab 2 - Phân loại độ sâu & Độ bất định nhận thức R-EDL
    const conf = c.confidence || 0.0;
    const isAbstain = noBurn || (conf < 60.0) || Boolean(c.is_abstaining);
    const confEl = document.getElementById('metric-confidence');
    const barConfEl = document.getElementById('bar-confidence');
    const tab1ConfBadge = document.getElementById('tab1-confidence-badge');
    const tab1EdlSummary = document.getElementById('tab1-edl-summary');
    if (confEl) {
      confEl.innerText = noBurn ? '0,0 % (Không có bỏng)' : `${conf.toFixed(1).replace('.', ',')} %`;
      confEl.className = isAbstain ? 'font-bold text-red-600 tabular-nums' : 'font-bold text-orange-600 tabular-nums';
    }
    if (barConfEl) {
      barConfEl.style.width = `${Math.min(100, conf)}%`;
      barConfEl.className = isAbstain ? 'h-full bg-red-500 rounded-full' : 'h-full bg-orange-500 rounded-full';
    }

    const edlUBadge = document.getElementById('badge-edl-u-value');
    const edlGateDetail = document.getElementById('text-edl-gate-detail');
    const uVal = c.epistemic_uncertainty !== undefined && c.epistemic_uncertainty !== null ? Number(c.epistemic_uncertainty) : null;
    const tauVal = c.uncertainty_threshold !== undefined && c.uncertainty_threshold !== null ? Number(c.uncertainty_threshold) : 0.1180;
    if (tab1ConfBadge) {
      tab1ConfBadge.innerText = noBurn ? '0,0 %' : `${conf.toFixed(1).replace('.', ',')} %`;
      tab1ConfBadge.className = isAbstain ? 'text-[14px] font-bold text-red-600 tabular-nums shrink-0' : 'text-[14px] font-bold text-emerald-700 tabular-nums shrink-0';
    }
    if (tab1EdlSummary) {
      if (noBurn) tab1EdlSummary.innerText = '0 px · Không phát hiện vết bỏng';
      else if (uVal !== null) tab1EdlSummary.innerText = `u = ${uVal.toFixed(4)} (${uVal > tauVal ? '> τ → ABSTAIN' : '≤ τ → ACCEPT'}) · τ₈₅% = ${tauVal.toFixed(4)}`;
      else tab1EdlSummary.innerText = 'Phiên lưu lịch sử cũ (không có giá trị u)';
    }
    if (edlUBadge && edlGateDetail) {
      if (noBurn) {
        edlUBadge.innerText = 'NO_BURN (0 px)';
        edlUBadge.className = 'px-2.5 py-1 rounded-lg font-bold tabular-nums bg-slate-200 text-slate-700';
        edlGateDetail.innerText = 'Giai đoạn 1 không phát hiện vết bỏng — bỏ qua phân loại độ sâu';
      } else if (uVal !== null) {
        const exceeded = uVal > tauVal;
        edlUBadge.innerText = `u = ${uVal.toFixed(4)} · ${exceeded ? 'ABSTAIN' : 'ACCEPT'}`;
        edlUBadge.className = exceeded
          ? 'px-2.5 py-1 rounded-lg font-bold tabular-nums bg-red-100 text-red-800'
          : 'px-2.5 py-1 rounded-lg font-bold tabular-nums bg-emerald-100 text-emerald-800';
        edlGateDetail.innerText = `Ngưỡng phân luồng an toàn τ₈₅% = ${tauVal.toFixed(4)} (${exceeded ? 'Vượt ngưỡng → Chuyển bác sĩ' : 'Đạt chuẩn an toàn'})`;
      } else {
        edlUBadge.innerText = 'N/A (Lịch sử)';
        edlUBadge.className = 'px-2.5 py-1 rounded-lg font-bold tabular-nums bg-slate-100 text-slate-600';
        edlGateDetail.innerText = 'Phiên lưu cũ trước khi cập nhật R-EDL u';
      }
    }

    // Toggle chốt chặn đạo đức y tế (Selective Clinical Triage / Abstention)
    const lowConfBox = document.getElementById('box-low-confidence-warning');
    const lowConfMsg = document.getElementById('text-low-confidence-msg');
    const tab5AbstainBanner = document.getElementById('tab5-abstention-banner');
    if (lowConfBox) {
      if (isAbstain) {
        if (lowConfMsg && c.abstain_message) lowConfMsg.innerText = c.abstain_message;
        lowConfBox.classList.remove('hidden');
      } else {
        lowConfBox.classList.add('hidden');
      }
    }
    if (tab5AbstainBanner) {
      if (isAbstain) tab5AbstainBanner.classList.remove('hidden');
      else tab5AbstainBanner.classList.add('hidden');
    }

    const probs = c.probabilities || {};
    const p1 = probs['Độ 1 (Superficial)'] || probs['Độ 1'] || 0.0;
    const p2 = probs['Độ 2 (Partial Thickness)'] || probs['Độ 2'] || 0.0;
    const p3 = probs['Độ 3 (Full Thickness)'] || probs['Độ 3'] || 0.0;

    const setProb = (idBar, idLabel, val) => {
      const barEl = document.getElementById(idBar);
      const labelEl = document.getElementById(idLabel);
      if (barEl) barEl.style.width = `${Math.min(100, val)}%`;
      if (labelEl) labelEl.innerText = `${val.toFixed(1).replace('.', ',')}%`;
    };

    setProb('bar-prob-1', 'label-prob-1', p1);
    setProb('bar-prob-2', 'label-prob-2', p2);
    setProb('bar-prob-3', 'label-prob-3', p3);

    const roiImg = document.getElementById('img-roi-display');
    if (roiImg) roiImg.src = imgs.roi || imgs.original || '';

    // 6. Tab 3 - Grad-CAM XAI
    const gradImg = document.getElementById('img-gradcam-display');
    if (gradImg) {
      gradImg.src = imgs.gradcam || imgs.overlay || imgs.original || '';
    }

    // 7. Tab 4 - Phác đồ bù dịch Parkland
    const totalMlEl = document.getElementById('parkland-total-ml');
    const ml8hEl = document.getElementById('parkland-8h-ml');
    const rate8hEl = document.getElementById('parkland-rate-8h');
    const ml16hEl = document.getElementById('parkland-16h-ml');
    const rate16hEl = document.getElementById('parkland-rate-16h');
    const subtextEl = document.getElementById('parkland-time-subtext');
    const elapsedPill = document.getElementById('parkland-elapsed-pill');
    const barElapsed = document.getElementById('bar-parkland-elapsed');
    const statusHeading = document.getElementById('parkland-status-heading');
    const fluidTypeLabel = document.getElementById('parkland-fluid-type-label');
    const indicationAlert = document.getElementById('parkland-indication-alert');
    const phaseContainer = document.getElementById('parkland-phase-container');

    const tbsa = m.estimated_tbsa_pct || 0.0;
    const isIndicated = (pk && typeof pk.indicated === 'boolean') ? pk.indicated : (tbsa >= 10.0);
    const calculatedMl = (pk && pk.calculated_raw_ml) || (4.0 * (p.weight_kg || 68.0) * tbsa);
    const normBanner = document.getElementById('parkland-normalization-banner');
    if (normBanner) {
      if (m.calibration_mode === 'ruler' && m.area_cm2) {
        normBanner.innerHTML = `
          <strong>Quy đổi Vật lý trước khi tính Parkland:</strong>
          Đo trực tiếp từ thước chuẩn trong ảnh được <code>${Number(m.area_cm2).toFixed(1).replace('.', ',')} cm²</code>
          chia cho tổng diện tích da cơ thể (BSA Mosteller) → <strong>${formatTBSA(tbsa)}% TBSA thực tế</strong>.
        `;
      } else {
        normBanner.innerHTML = `
          <strong>Chuẩn hóa Giải phẫu trước khi tính Parkland:</strong>
          Từ <code>${pctFrame.toFixed(1).replace('.', ',')}%</code> khung ảnh → tách phông nền còn
          <code>${pctBurnSkin.toFixed(1).replace('.', ',')}%</code> diện tích da vùng <strong>${regName} (${regWeight}%)</strong>
          ${regCov < 0.99 ? `× <code>${Math.round(regCov * 100)}%</code> khung vùng ` : ''}
          → <strong>${formatTBSA(tbsa)}% TBSA thực tế</strong> (tránh sai lệch dịch truyền do tiêu cự camera).
        `;
      }
    }

    if (indicationAlert) {
      indicationAlert.classList.remove('hidden');
      if (!isIndicated) {
        if (isDegree3) {
          indicationAlert.className = 'p-4 rounded-xl bg-amber-50 border border-amber-300 text-amber-950 flex flex-col gap-1.5';
          indicationAlert.innerHTML = `
            <div class="flex items-center gap-2 font-bold text-amber-900 text-[14px]">
              <span class="material-symbols-outlined text-[20px] text-amber-600">warning</span>
              <span>BỎNG ĐỘ 3 DIỆN TÍCH NHỎ (${formatTBSA(tbsa)}% TBSA) — KHÔNG CÓ NGUY CƠ SỐC BỎNG</span>
            </div>
            <p class="text-[13px] text-amber-900/90 leading-relaxed">
              • <strong>Không truyền dịch tĩnh mạch:</strong> Diện tích vết bỏng nhỏ (${formatTBSA(tbsa)}% TBSA) không làm thất thoát thể tích tuần hoàn. Tuyệt đối KHÔNG truyền dịch tĩnh mạch để tránh phù phổi cấp và suy tim.<br>
              • <strong>Chỉ định bắt buộc:</strong> Bù nước đường uống (Oresol) theo nhu cầu. Bắt buộc đến cơ sở y tế để bác sĩ ngoại khoa Bỏng <strong>CẮT LỌC MÔ HOẠI TỬ (Debridement)</strong> và tiêm phòng uốn ván.
            </p>
          `;
        } else {
          indicationAlert.className = 'p-4 rounded-xl bg-emerald-50 border border-emerald-300 text-emerald-950 flex flex-col gap-1.5';
          indicationAlert.innerHTML = `
            <div class="flex items-center gap-2 font-bold text-emerald-900 text-[14px]">
              <span class="material-symbols-outlined text-[20px] text-emerald-600">check_circle</span>
              <span>DIỆN TÍCH TỔN THƯƠNG NHỎ (${formatTBSA(tbsa)}% TBSA) — KHÔNG CẦN TRUYỀN DỊCH TĨNH MẠCH</span>
            </div>
            <p class="text-[13px] text-emerald-900/90 leading-relaxed">
              Vết bỏng chiếm ${formatTBSA(tbsa)}% TBSA, cơ thể không bị sốc mất nước. Bệnh nhân chỉ cần bù nước qua đường uống (Oresol, nước ấm) và tiến hành chăm sóc sát trùng, băng gạc tại chỗ theo hướng dẫn ở <strong>Tab 5</strong>.
            </p>
          `;
        }
      } else {
        indicationAlert.className = 'p-4 rounded-xl bg-red-50 border border-red-300 text-red-950 flex flex-col gap-1.5';
        indicationAlert.innerHTML = `
          <div class="flex items-center gap-2 font-bold text-red-900 text-[14px]">
            <span class="material-symbols-outlined text-[20px] text-red-600">emergency</span>
            <span>CHỈ ĐỊNH CẤP CỨU TRUYỀN DỊCH HỒI SỨC THEO PHÁC ĐỒ PARKLAND</span>
          </div>
          <p class="text-[13px] text-red-900/90 leading-relaxed">
            Diện tích tổn thương rộng (${formatTBSA(tbsa)}% TBSA), nguy cơ sốc giảm thể tích cao. Bắt buộc truyền 50% tổng lượng dịch trong 8 giờ đầu tính từ lúc bị bỏng.
          </p>
        `;
      }
    }

    if (statusHeading) {
      statusHeading.innerText = isIndicated ? 'Tổng lượng dịch truyền trong 24 giờ đầu' : 'Tình trạng: Không có chỉ định truyền dịch tĩnh mạch';
    }
    if (fluidTypeLabel) {
      fluidTypeLabel.innerText = isIndicated ? 'Dung dịch Ringer Lactate' : 'Bù nước đường uống (Oresol)';
    }

    if (totalMlEl) {
      if (isIndicated) {
        totalMlEl.className = 'text-[28px] font-extrabold text-[#007AFF] tabular-nums block';
        totalMlEl.innerText = `${Math.round(calculatedMl).toLocaleString()} ml`;
      } else {
        totalMlEl.className = 'text-[22px] font-extrabold text-emerald-600 tabular-nums block';
        totalMlEl.innerText = '0 ml (Uống Oresol)';
      }
    }

    if (phaseContainer) {
      if (!isIndicated) {
        phaseContainer.classList.add('opacity-40');
      } else {
        phaseContainer.classList.remove('opacity-40');
      }
    }

    const intervalLabelEl = document.getElementById('parkland-interval-label');
    const pkInterval = pk && pk.uncertainty_interval_ml ? pk.uncertainty_interval_ml : null;
    if (intervalLabelEl) {
      if (isIndicated && pkInterval && pkInterval.raw_24h_low_ml !== undefined && pkInterval.raw_24h_high_ml !== undefined) {
        intervalLabelEl.innerText = `Khoảng bất định 5-Fold: ${Math.round(pkInterval.raw_24h_low_ml).toLocaleString()} – ${Math.round(pkInterval.raw_24h_high_ml).toLocaleString()} ml`;
        intervalLabelEl.classList.remove('hidden');
      } else {
        intervalLabelEl.classList.add('hidden');
      }
    }

    const safetyNotesBox = document.getElementById('box-parkland-safety-notes');
    const isLateOver8h = Boolean(pk && pk.late_presentation_over_8h);
    const isPediatricCase = Boolean((pk && pk.is_pediatric) || (p.age !== null && p.age !== undefined && Number(p.age) < 15));
    if (safetyNotesBox) {
      const notesHtml = [];
      if (pk && pk.borderline_10pct_warning) {
        notesHtml.push(`<div class="p-3 rounded-xl bg-red-50 border border-red-300 text-red-900"><strong>⚠️ Cảnh báo ranh giới sốc 10% TBSA:</strong> Khoảng bất định diện tích 5-Fold cắt ngang mốc 10% TBSA. Cần bác sĩ đo lại trực tiếp trước khi truyền dịch.</div>`);
      }
      if (isLateOver8h && isIndicated) {
        notesHtml.push(`<div class="p-3 rounded-xl bg-red-50 border border-red-300 text-red-900"><strong>🚨 Chốt chặn nhập viện muộn (≥ 8 giờ):</strong> Đã khóa cơ chế tự động chia dồn 50% dịch đầu vào khoảng thời gian ngắn để phòng phù phổi cấp. Bác sĩ hồi sức cần điều chỉnh tốc độ truyền theo lưu lượng nước tiểu (0,5–1,0 ml/kg/giờ).</div>`);
      }
      if (isPediatricCase && isIndicated) {
        notesHtml.push(`<div class="p-3 rounded-xl bg-indigo-50 border border-indigo-200 text-indigo-950"><strong>👶 Lưu ý Nhi khoa (&lt; 15 tuổi):</strong> Trẻ em có dự trữ glycogen thấp; ngoài dịch hồi sức Ringer Lactate theo Parkland cần phối hợp thêm dịch duy trì đường tĩnh mạch có Glucose theo công thức <strong>Holliday-Segar (4-2-1)</strong>.</div>`);
      }
      if (notesHtml.length > 0 && !noBurn) {
        safetyNotesBox.innerHTML = notesHtml.join('');
        safetyNotesBox.classList.remove('hidden');
      } else {
        safetyNotesBox.innerHTML = '';
        safetyNotesBox.classList.add('hidden');
      }
    }

    const burnTime = (m.burn_time_hours !== undefined && m.burn_time_hours !== null) ? Number(m.burn_time_hours) : 2.0;
    const rem8h = Math.max(0.5, 8.0 - burnTime);
    const first8h = isIndicated ? ((pk && pk.first_8h_ml !== undefined && pk.first_8h_ml !== null) ? Number(pk.first_8h_ml) : (calculatedMl * 0.5)) : 0;
    const rate8h = isIndicated ? ((pk && pk.rate_first_8h_ml_h !== undefined && pk.rate_first_8h_ml_h !== null) ? Number(pk.rate_first_8h_ml_h) : (isLateOver8h ? 0 : (first8h / rem8h))) : 0;
    const next16h = isIndicated ? ((pk && pk.next_16h_ml !== undefined && pk.next_16h_ml !== null) ? Number(pk.next_16h_ml) : (calculatedMl - first8h)) : 0;
    const rate16h = isIndicated ? ((pk && pk.rate_next_16h_ml_h !== undefined && pk.rate_next_16h_ml_h !== null) ? Number(pk.rate_next_16h_ml_h) : (next16h / 16.0)) : 0;

    if (ml8hEl) ml8hEl.innerText = isIndicated ? (isLateOver8h ? 'Khóa chia dồn (≥ 8h)' : `${Math.round(first8h).toLocaleString()} ml`) : '0 ml';
    if (rate8hEl) rate8hEl.innerText = isIndicated ? (isLateOver8h ? 'Điều chỉnh theo nước tiểu' : `${rate8h.toFixed(1)} ml/h (~${Math.round(rate8h / 3)} gtt/p)`) : 'Không truyền tĩnh mạch';
    if (ml16hEl) ml16hEl.innerText = isIndicated ? `${Math.round(next16h).toLocaleString()} ml` : '0 ml';
    if (rate16hEl) rate16hEl.innerText = isIndicated ? `${rate16h.toFixed(1)} ml/h (~${Math.round(rate16h / 3)} gtt/p)` : 'Không truyền tĩnh mạch';

    if (subtextEl) {
      subtextEl.innerText = isIndicated
        ? (isLateOver8h
            ? `Bệnh nhân đến muộn (${burnTime}h ≥ 8h) · Đã khóa chia liều dồn phòng phù phổi cấp`
            : `Đã tiêu tốn ${burnTime}h từ khi bỏng · Còn lại ${rem8h.toFixed(1)}h để truyền hết 50% giai đoạn 1`)
        : `Tổn thương diện tích nhỏ hoặc không có vết bỏng, không chỉ định truyền dịch tĩnh mạch.`;
    }
    if (elapsedPill) elapsedPill.innerText = `Đã qua: ${burnTime}h`;
    const elapsedPct = Math.min(100, (burnTime / 8.0) * 100);
    if (barElapsed) barElapsed.style.width = isIndicated ? `${elapsedPct}%` : '0%';

    // 8. Tab 5 - Phác đồ Chăm sóc & Phục hồi Động (Truy xuất từ KB y khoa gốc)
    this.renderCareProtocol(data.care_protocol);

    // Mặc định chuyển về Tab 1 & chế độ Thanh trượt chuẩn
    this.setDisplayMode('split');
    this.switchResultTab('segmentation');
  }

  static renderCareProtocol(protocol) {
    const titleEl = document.getElementById('tab5-protocol-title');
    const badgeEl = document.getElementById('tab5-protocol-badge');
    const sourceEl = document.getElementById('tab5-protocol-source');
    const stepsEl = document.getElementById('tab5-protocol-steps');
    const nutritionEl = document.getElementById('tab5-nutrition-list');
    if (!protocol || !stepsEl) return;

    if (titleEl && protocol.title) titleEl.innerText = protocol.title;
    if (badgeEl && protocol.badge) {
      const badgeStyles = {
        red: 'bg-red-50 text-red-700 border-red-200',
        orange: 'bg-orange-50 text-orange-700 border-orange-200',
        amber: 'bg-amber-50 text-amber-800 border-amber-300',
        emerald: 'bg-emerald-50 text-emerald-700 border-emerald-200',
        slate: 'bg-slate-100 text-slate-700 border-slate-300',
      };
      badgeEl.className = `px-2.5 py-1 rounded-full text-[11.5px] font-semibold border ${badgeStyles[protocol.badge_tone] || badgeStyles.emerald}`;
      badgeEl.innerText = protocol.badge;
    }
    if (sourceEl && protocol.source_citation) {
      const verifiedTag = protocol.kb_verified ? ' · ✓ Đã đối chiếu tệp nguồn' : '';
      sourceEl.innerHTML = `<span class="material-symbols-outlined text-[16px] text-blue-600 shrink-0">menu_book</span><span>${protocol.source_citation}${verifiedTag}</span>`;
    }

    const stepToneMap = {
      red: { box: 'bg-red-50 border-red-200', num: 'bg-red-600', title: 'text-red-950', text: 'text-red-900' },
      warning: { box: 'bg-amber-50/80 border-amber-200', num: 'bg-amber-600', title: 'text-amber-950', text: 'text-amber-900' },
      emerald: { box: 'bg-gray-50 border-gray-200', num: 'bg-emerald-600', title: 'text-gray-900', text: 'text-gray-700' },
      neutral: { box: 'bg-slate-50 border-slate-200', num: 'bg-slate-600', title: 'text-slate-900', text: 'text-slate-700' },
    };

    const steps = Array.isArray(protocol.steps) ? protocol.steps : [];
    stepsEl.innerHTML = steps.map((s) => {
      const st = stepToneMap[s.tone] || stepToneMap.emerald;
      return `
        <div class="flex items-start gap-3.5 p-3.5 rounded-xl border ${st.box}">
          <div class="w-7 h-7 rounded-full ${st.num} text-white flex items-center justify-center font-bold text-[13px] shrink-0 mt-0.5">${s.num}</div>
          <div>
            <strong class="${st.title} font-bold text-[14px] block mb-1">${s.title}</strong>
            <p class="${st.text} leading-relaxed">${s.detail}</p>
          </div>
        </div>
      `;
    }).join('');

    if (nutritionEl) {
      const items = Array.isArray(protocol.nutrition) ? protocol.nutrition : [];
      nutritionEl.innerHTML = items.map((n) => {
        const iconColor = n.tone === 'bad' ? 'text-red-500' : (n.tone === 'neutral' ? 'text-slate-500' : 'text-green-600');
        return `
          <li class="flex items-start gap-2">
            <span class="material-symbols-outlined ${iconColor} text-[16px] shrink-0 mt-0.5">${n.icon || 'check'}</span>
            <span><strong>${n.title}</strong> ${n.detail}</span>
          </li>
        `;
      }).join('');
    }
  }
}

