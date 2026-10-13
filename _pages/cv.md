---
layout: single
title: "CV"
permalink: /cv/
author_profile: true
redirect_from:
  - /resume
---

<style>
/* ================================================================
   CV Beautiful — all styles scoped to .cv-beautiful
   ================================================================ */
.cv-beautiful {
  font-family: -apple-system, "Helvetica Neue", Arial, sans-serif;
  color: var(--global-text-color);
}

/* --- Tab navigation --- */
.cv-tabs {
  display: flex;
  gap: 0;
  margin-bottom: 2rem;
  border-bottom: 2px solid var(--global-border-color);
}
.cv-tab {
  background: none;
  border: none;
  padding: 0.55rem 1.3rem;
  font-size: 0.9rem;
  font-weight: 600;
  color: var(--global-text-color);
  cursor: pointer;
  border-bottom: 3px solid transparent;
  margin-bottom: -2px;
  transition: color 0.18s ease, border-color 0.18s ease;
  letter-spacing: 0.025em;
  opacity: 0.65;
}
.cv-tab:hover { opacity: 1; color: var(--global-link-color); }
.cv-tab.active { opacity: 1; color: var(--global-link-color); border-bottom-color: var(--global-link-color); }

/* --- Section visibility --- */
.cv-section { display: none; }
.cv-section.active {
  display: block;
  animation: cvIn 0.28s ease both;
}
@keyframes cvIn {
  from { opacity: 0; transform: translateY(6px); }
  to   { opacity: 1; transform: translateY(0); }
}

/* ================================================================
   EDUCATION — 2-column card grid with official logo area
   ================================================================ */
.cv-edu-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 1.25rem;
}
@media (max-width: 780px) { .cv-edu-grid { grid-template-columns: 1fr 1fr; } }
@media (max-width: 480px) { .cv-edu-grid { grid-template-columns: 1fr; } }

.cv-edu-card {
  border-radius: 14px;
  overflow: hidden;
  border: 1px solid var(--global-border-color);
  background: var(--global-bg-color);
  box-shadow: 0 2px 10px rgba(0,0,0,0.07);
  transition: transform 0.2s ease, box-shadow 0.2s ease;
  display: flex;
  flex-direction: column;
}
.cv-edu-card:hover {
  transform: translateY(-3px);
  box-shadow: 0 8px 26px rgba(0,0,0,0.13);
}

/* White logo area — always white so official logos render in their natural colors */
.cv-edu-logo-area {
  background: #ffffff;
  border-bottom: 1px solid var(--global-border-color);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 1.5rem 1.25rem;
  min-height: 100px;
}
.cv-edu-logo-img {
  max-height: 70px;
  max-width: 100%;
  width: auto;
  object-fit: contain;
  display: block;
}

.cv-edu-body {
  padding: 1rem 1.25rem 1.3rem;
  flex: 1;
}
.cv-edu-body .degree-type {
  font-size: 0.73rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--global-link-color);
  margin-bottom: 0.3rem;
}
.cv-edu-body .degree-field {
  font-size: 1rem;
  font-weight: 600;
  color: var(--global-text-color);
  line-height: 1.4;
  margin-bottom: 0.55rem;
}
.cv-edu-body .degree-meta {
  font-size: 0.78rem;
  opacity: 0.55;
  display: flex;
  align-items: center;
  gap: 0.35rem;
}

/* ================================================================
   EXPERIENCE — expandable rows
   ================================================================ */
.cv-xp-list {
  display: flex;
  flex-direction: column;
  gap: 0.6rem;
}

.cv-xp-item {
  border: 1px solid var(--global-border-color);
  border-radius: 11px;
  overflow: hidden;
  background: var(--global-bg-color);
  transition: box-shadow 0.2s ease;
}
.cv-xp-item:hover { box-shadow: 0 3px 14px rgba(0,0,0,0.09); }

/* Clickable header row */
.cv-xp-row {
  display: flex;
  align-items: center;
  gap: 0.85rem;
  padding: 0.85rem 1rem;
  cursor: pointer;
  position: relative;
  user-select: none;
  -webkit-user-select: none;
}
/* Left accent stripe in institution color */
.cv-xp-row::before {
  content: '';
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  width: 3px;
  background: var(--cv-accent, #52adc8);
  border-radius: 11px 0 0 11px;
  transition: width 0.2s ease;
}
.cv-xp-item.open .cv-xp-row::before { width: 4px; }

/* Text group */
.cv-xp-info { flex: 1; min-width: 0; }
.cv-xp-company {
  font-weight: 700;
  font-size: 0.93rem;
  color: var(--global-text-color);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.cv-xp-loc {
  font-size: 0.74rem;
  opacity: 0.55;
  margin-top: 0.08rem;
}
.cv-xp-roles-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.3rem;
  margin-top: 0.42rem;
}
.cv-xp-role-chip {
  font-size: 0.7rem;
  font-weight: 500;
  color: var(--global-text-color);
  background: rgba(0,0,0,0.055);
  border-radius: 4px;
  padding: 0.1rem 0.45rem;
  opacity: 0.82;
}

/* Right: date + chevron */
.cv-xp-right {
  display: flex;
  flex-direction: column;
  align-items: flex-end;
  gap: 0.25rem;
  flex-shrink: 0;
}
.cv-xp-years {
  font-size: 0.76rem;
  font-weight: 600;
  color: var(--global-link-color);
  white-space: nowrap;
}
.cv-xp-chevron {
  font-size: 0.65rem;
  opacity: 0.45;
  transition: transform 0.25s ease, opacity 0.2s ease;
}
.cv-xp-item.open .cv-xp-chevron {
  transform: rotate(180deg);
  opacity: 0.7;
}

/* Expandable body */
.cv-xp-body {
  max-height: 0;
  overflow: hidden;
  transition: max-height 0.35s cubic-bezier(0.4,0,0.2,1);
}
.cv-xp-item.open .cv-xp-body {
  max-height: 220px;
}
.cv-xp-body-inner {
  padding: 0 1rem 1rem 1rem;
  border-top: 1px solid var(--global-border-color);
  padding-top: 0.85rem;
}
.cv-xp-desc {
  font-size: 0.86rem;
  line-height: 1.65;
  opacity: 0.82;
  margin-bottom: 0.7rem;
}

/* Tags */
.cv-tags {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
}
.cv-tag {
  background: rgba(82,173,200,0.1);
  color: var(--global-link-color);
  border: 1px solid rgba(82,173,200,0.28);
  padding: 0.18rem 0.6rem;
  border-radius: 20px;
  font-size: 0.73rem;
  font-weight: 500;
}

</style>

<div class="cv-beautiful">

<!-- ── Tab Navigation ──────────────────────────────────────────────── -->
<nav class="cv-tabs" id="cv-tabs">
  <button class="cv-tab active" data-tab="education">
    <i class="fas fa-graduation-cap" style="margin-right:0.35em;font-size:0.82em;"></i>Education
  </button>
  <button class="cv-tab" data-tab="experience">
    <i class="fas fa-briefcase" style="margin-right:0.35em;font-size:0.82em;"></i>Experience
  </button>
</nav>

<!-- ================================================================
     EDUCATION
     ================================================================ -->
<div class="cv-section active" id="cv-education">
  <div class="cv-edu-grid">

    <!-- Harvard -->
    <div class="cv-edu-card" style="border-top: 4px solid #A51C30;">
      <div class="cv-edu-logo-area">
        <img src="{{ site.baseurl }}/images/harvard-logo.png"
             alt="Harvard University"
             class="cv-edu-logo-img"></div>
      <div class="cv-edu-body">
        <div class="degree-type">Master of Science</div>
        <div class="degree-field">Computational Biology &amp; Quantitative Genetics</div>
        <div class="degree-meta"><i class="fas fa-map-marker-alt" style="font-size:0.68rem;"></i> Cambridge, MA, USA</div>
        <div class="degree-meta"><i class="fas fa-calendar-alt" style="font-size:0.68rem;"></i> Graduated 2023</div>
      </div>
    </div>

    <!-- École Polytechnique -->
    <div class="cv-edu-card" style="border-top: 4px solid #003189;">
      <div class="cv-edu-logo-area">
        <img src="{{ site.baseurl }}/images/polytechnique-logo.png"
             alt="École Polytechnique"
             class="cv-edu-logo-img"></div>
      <div class="cv-edu-body">
        <div class="degree-type">Bachelor of Science</div>
        <div class="degree-field">Mathematics &amp; Computer Science<br>
          <span style="font-weight:400;font-size:0.88rem;opacity:0.75;">Minor in Biology</span>
        </div>
        <div class="degree-meta"><i class="fas fa-map-marker-alt" style="font-size:0.68rem;"></i> Paris, France</div>
        <div class="degree-meta"><i class="fas fa-calendar-alt" style="font-size:0.68rem;"></i> Graduated 2021</div>
      </div>
    </div>

    <!-- Lycée PMF -->
    <div class="cv-edu-card" style="border-top: 4px solid #1a5276;">
      <div class="cv-edu-logo-area">
        <img src="{{ site.baseurl }}/images/lycee-pmf-logo.png"
             alt="Lycée Français de Tunis - Pierre Mendès France"
             class="cv-edu-logo-img"></div>
      <div class="cv-edu-body">
        <div class="degree-type">Baccalauréat Scientifique</div>
        <div class="degree-field">Lycée Français de Tunis<br>
          <span style="font-weight:400;font-size:0.88rem;opacity:0.75;">Pierre Mendès France</span>
        </div>
        <div class="degree-meta"><i class="fas fa-map-marker-alt" style="font-size:0.68rem;"></i> Tunis, Tunisia</div>
        <div class="degree-meta"><i class="fas fa-calendar-alt" style="font-size:0.68rem;"></i> Graduated 2018</div>
      </div>
    </div>

  </div>
</div>

<!-- ================================================================
     EXPERIENCE — expandable rows
     ================================================================ -->
<div class="cv-section" id="cv-experience">
  <div class="cv-xp-list">

    <!-- Orakl Oncology -->
    <div class="cv-xp-item" style="--cv-accent:#6B3FA0;">
      <div class="cv-xp-row">
        <div class="cv-xp-info">
          <div class="cv-xp-company">Orakl Oncology</div>
          <div class="cv-xp-loc">AI &middot; Paris, France</div>
          <div class="cv-xp-roles-row">
            <span class="cv-xp-role-chip">Senior ML Engineer</span>
          </div>
        </div>
        <div class="cv-xp-right">
          <div class="cv-xp-years">Sep 2026 – now</div>
          <div class="cv-xp-chevron"><i class="fas fa-chevron-down"></i></div>
        </div>
      </div>
      <div class="cv-xp-body">
        <div class="cv-xp-body-inner">
          <p class="cv-xp-desc">Leading agentic strategy and architecture and shipping production-grade agentic pipelines. Contributing to AI x Bio research projects, from prototype to production.</p>
          <div class="cv-tags">
            <span class="cv-tag">Agentic AI</span>
            <span class="cv-tag">Machine Learning</span>
            <span class="cv-tag">AI for Biology</span>
            <span class="cv-tag">Oncology</span>
          </div>
        </div>
      </div>
    </div>

    <!-- Moderna -->
    <div class="cv-xp-item" style="--cv-accent:#009FDF;">
      <div class="cv-xp-row">
        <div class="cv-xp-info">
          <div class="cv-xp-company">Moderna</div>
          <div class="cv-xp-loc">Data Science &amp; AI &middot; Cambridge, MA</div>
          <div class="cv-xp-roles-row">
            <span class="cv-xp-role-chip">Scientist</span>
            <span class="cv-xp-role-chip">Associate Scientist</span>
            <span class="cv-xp-role-chip">Sr. Research Associate</span>
            <span class="cv-xp-role-chip">Intern</span>
          </div>
        </div>
        <div class="cv-xp-right">
          <div class="cv-xp-years">Jun 2022 – Sep 2026</div>
          <div class="cv-xp-chevron"><i class="fas fa-chevron-down"></i></div>
        </div>
      </div>
      <div class="cv-xp-body">
        <div class="cv-xp-body-inner">
          <p class="cv-xp-desc">Research at the intersection of Machine Learning and Genomics. I also work on developing Agentic pipelines, Computer Vision methods and contribute to Protein Engineering projects.</p>
          <div class="cv-tags">
            <span class="cv-tag">Machine Learning</span>
            <span class="cv-tag">Genomics</span>
            <span class="cv-tag">Computer Vision</span>
            <span class="cv-tag">AI for Biology</span>
          </div>
        </div>
      </div>
    </div>

    <!-- Harvard Medical School -->
    <div class="cv-xp-item" style="--cv-accent:#A51C30;">
      <div class="cv-xp-row">
        <div class="cv-xp-info">
          <div class="cv-xp-company">Harvard Medical School</div>
          <div class="cv-xp-loc">Boston, MA</div>
          <div class="cv-xp-roles-row">
            <span class="cv-xp-role-chip">Research Assistant</span>
          </div>
        </div>
        <div class="cv-xp-right">
          <div class="cv-xp-years">Oct 2021 – May 2022</div>
          <div class="cv-xp-chevron"><i class="fas fa-chevron-down"></i></div>
        </div>
      </div>
      <div class="cv-xp-body">
        <div class="cv-xp-body-inner">
          <p class="cv-xp-desc">Computational analysis of single-cell RNA sequencing data and developing a novel method for cancer immunology.</p>
          <div class="cv-tags">
            <span class="cv-tag">scRNA-seq</span>
            <span class="cv-tag">Cancer Immunology</span>
            <span class="cv-tag">Bioinformatics</span>
          </div>
        </div>
      </div>
    </div>

    <!-- University of Bristol -->
    <div class="cv-xp-item" style="--cv-accent:#CC0000;">
      <div class="cv-xp-row">
        <div class="cv-xp-info">
          <div class="cv-xp-company">University of Bristol</div>
          <div class="cv-xp-loc">Carazo Salas Lab &middot; Bristol, UK</div>
          <div class="cv-xp-roles-row">
            <span class="cv-xp-role-chip">Computer Vision Research Intern</span>
          </div>
        </div>
        <div class="cv-xp-right">
          <div class="cv-xp-years">Feb – Mar 2021</div>
          <div class="cv-xp-chevron"><i class="fas fa-chevron-down"></i></div>
        </div>
      </div>
      <div class="cv-xp-body">
        <div class="cv-xp-body-inner">
          <p class="cv-xp-desc">Deep learning interpolation for multicolour fluorescence microscopy videos (Bachelor thesis).</p>
          <div class="cv-tags">
            <span class="cv-tag">Deep Learning</span>
            <span class="cv-tag">Computer Vision</span>
            <span class="cv-tag">Fluorescence Microscopy</span>
          </div>
        </div>
      </div>
    </div>

    <!-- CNRS -->
    <div class="cv-xp-item" style="--cv-accent:#003A6C;">
      <div class="cv-xp-row">
        <div class="cv-xp-info">
          <div class="cv-xp-company">CNRS · Amibio Team (LIX)</div>
          <div class="cv-xp-loc">Palaiseau, France</div>
          <div class="cv-xp-roles-row">
            <span class="cv-xp-role-chip">Bioinformatics Research Assistant</span>
          </div>
        </div>
        <div class="cv-xp-right">
          <div class="cv-xp-years">Jun – Dec 2020</div>
          <div class="cv-xp-chevron"><i class="fas fa-chevron-down"></i></div>
        </div>
      </div>
      <div class="cv-xp-body">
        <div class="cv-xp-body-inner">
          <p class="cv-xp-desc">Sampling RNA alignments to assess evolutionary significance of substructures; software development for the method.</p>
          <div class="cv-tags">
            <span class="cv-tag">RNA Alignment</span>
            <span class="cv-tag">Evolutionary Biology</span>
            <span class="cv-tag">Bioinformatics</span>
          </div>
        </div>
      </div>
    </div>

    <!-- Microsoft -->
    <div class="cv-xp-item" style="--cv-accent:#0078D4;">
      <div class="cv-xp-row">
        <div class="cv-xp-info">
          <div class="cv-xp-company">Microsoft</div>
          <div class="cv-xp-loc">Issy-les-Moulineaux, France</div>
          <div class="cv-xp-roles-row">
            <span class="cv-xp-role-chip">Software Engineer Intern</span>
          </div>
        </div>
        <div class="cv-xp-right">
          <div class="cv-xp-years">Jun – Jul 2019</div>
          <div class="cv-xp-chevron"><i class="fas fa-chevron-down"></i></div>
        </div>
      </div>
      <div class="cv-xp-body">
        <div class="cv-xp-body-inner">
          <p class="cv-xp-desc">Prototyped anomaly detection on time series with data from IoT sensors using Azure Anomaly Detector. Assessed the feasibility of the integration of a new anomaly detection model to Microsoft’s AI Builder.</p>
          <div class="cv-tags">
            <span class="cv-tag">Anomaly Detection</span>
            <span class="cv-tag">IoT</span>
            <span class="cv-tag">Azure</span>
            <span class="cv-tag">Time Series</span>
          </div>
        </div>
      </div>
    </div>

  </div>
</div>

</div><!-- end .cv-beautiful -->

<script>
(function () {
  /* Tab switching */
  document.querySelectorAll('.cv-tab').forEach(function (tab) {
    tab.addEventListener('click', function () {
      var target = this.dataset.tab;
      document.querySelectorAll('.cv-tab').forEach(function (t) { t.classList.remove('active'); });
      document.querySelectorAll('.cv-section').forEach(function (s) { s.classList.remove('active'); });
      this.classList.add('active');
      document.getElementById('cv-' + target).classList.add('active');
    });
  });

  /* Experience expandable rows */
  document.querySelectorAll('.cv-xp-row').forEach(function (row) {
    row.addEventListener('click', function () {
      var item = this.closest('.cv-xp-item');
      item.classList.toggle('open');
    });
  });
})();
</script>
